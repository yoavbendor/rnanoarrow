// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Yoav Bendor

// nanoarrow2parquet writer: maps an Arrow C Data Interface struct array to a
// Parquet file. The data path is deliberately thin -- for PLAIN, fixed-width
// columns the Parquet page body is byte-identical to the Arrow values buffer, so
// the column path is essentially a memcpy. The only real format work is the
// per-page headers and the trailing FileMetaData footer.

#include "nanoarrow2parquet/nanoarrow2parquet.h"

#include "compress.hpp"
#include "parquet_types.hpp"
#include "rle_bitpack.hpp"

#include <nanoarrow/nanoarrow.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace n2p {
namespace {

// ---- column type mapping -------------------------------------------------

enum class Extract { MemcpyFixed, WidenInt, Bool, ByteArray, Null, Dictionary };

struct ColumnSpec {
    std::string name;
    pq::Type type{};
    Extract extract{};
    bool has_converted = false;
    pq::ConvertedType converted{};
    int type_length = 0;   // FIXED_LEN_BYTE_ARRAY width
    int src_width = 0;     // MemcpyFixed: element bytes; WidenInt: 1 or 2; Dictionary: index bytes
    bool sign_extend = false;  // WidenInt; Dictionary: signed indices
    bool large_offsets = false;  // ByteArray / Dictionary values: 64-bit offsets
    bool nullable = false;  // OPTIONAL column -> definition levels in each page
};

// Parse an Arrow C format string into a ColumnSpec. `nullable` comes from the
// Arrow schema's ARROW_FLAG_NULLABLE. Returns std::nullopt for unsupported types
// (the caller emits N2P_UNSUPPORTED_TYPE).
std::optional<ColumnSpec> map_format(const char* format, std::string name,
                                     bool nullable, std::string& err) {
    ColumnSpec s;
    s.name = std::move(name);
    s.nullable = nullable;
    if (std::strcmp(format, "n") == 0) {  // null type: every value is null
        s.type = pq::Type::INT32;
        s.extract = Extract::Null;
        s.nullable = true;  // an all-null column is inherently OPTIONAL
        return s;
    }
    auto fixed = [&](pq::Type t, int width) {
        s.type = t;
        s.extract = Extract::MemcpyFixed;
        s.src_width = width;
    };
    if (std::strcmp(format, "b") == 0) {
        s.type = pq::Type::BOOLEAN;
        s.extract = Extract::Bool;
        return s;
    }
    if (std::strcmp(format, "c") == 0) {  // int8
        s.type = pq::Type::INT32; s.extract = Extract::WidenInt; s.src_width = 1;
        s.sign_extend = true; s.has_converted = true; s.converted = pq::ConvertedType::INT_8;
        return s;
    }
    if (std::strcmp(format, "C") == 0) {  // uint8
        s.type = pq::Type::INT32; s.extract = Extract::WidenInt; s.src_width = 1;
        s.has_converted = true; s.converted = pq::ConvertedType::UINT_8;
        return s;
    }
    if (std::strcmp(format, "s") == 0) {  // int16
        s.type = pq::Type::INT32; s.extract = Extract::WidenInt; s.src_width = 2;
        s.sign_extend = true; s.has_converted = true; s.converted = pq::ConvertedType::INT_16;
        return s;
    }
    if (std::strcmp(format, "S") == 0) {  // uint16
        s.type = pq::Type::INT32; s.extract = Extract::WidenInt; s.src_width = 2;
        s.has_converted = true; s.converted = pq::ConvertedType::UINT_16;
        return s;
    }
    if (std::strcmp(format, "i") == 0) { fixed(pq::Type::INT32, 4); return s; }
    if (std::strcmp(format, "I") == 0) {  // uint32
        fixed(pq::Type::INT32, 4);
        s.has_converted = true; s.converted = pq::ConvertedType::UINT_32; return s;
    }
    if (std::strcmp(format, "l") == 0) { fixed(pq::Type::INT64, 8); return s; }
    if (std::strcmp(format, "L") == 0) {  // uint64
        fixed(pq::Type::INT64, 8);
        s.has_converted = true; s.converted = pq::ConvertedType::UINT_64; return s;
    }
    if (std::strcmp(format, "f") == 0) { fixed(pq::Type::FLOAT, 4); return s; }
    if (std::strcmp(format, "g") == 0) { fixed(pq::Type::DOUBLE, 8); return s; }
    if (std::strncmp(format, "w:", 2) == 0) {  // fixed_size_binary:N
        const int n = std::atoi(format + 2);
        if (n <= 0) { err = "invalid fixed_size_binary width: " + std::string(format); return std::nullopt; }
        s.type = pq::Type::FIXED_LEN_BYTE_ARRAY; s.extract = Extract::MemcpyFixed;
        s.src_width = n; s.type_length = n;
        return s;
    }
    if (std::strcmp(format, "u") == 0 || std::strcmp(format, "U") == 0) {  // utf8 / large_utf8
        s.type = pq::Type::BYTE_ARRAY; s.extract = Extract::ByteArray;
        s.has_converted = true; s.converted = pq::ConvertedType::UTF8;
        s.large_offsets = (format[0] == 'U');
        return s;
    }
    if (std::strcmp(format, "z") == 0 || std::strcmp(format, "Z") == 0) {  // binary / large_binary
        s.type = pq::Type::BYTE_ARRAY; s.extract = Extract::ByteArray;
        s.large_offsets = (format[0] == 'Z');
        return s;
    }
    err = "unsupported Arrow type format: " + std::string(format ? format : "(null)");
    return std::nullopt;
}

// An Arrow dictionary-encoded column: `node->format` is the index type and `node->dictionary` the
// values. Written as a BYTE_ARRAY column (utf8 / binary values) whose Parquet dictionary is the
// Arrow dictionary.
std::optional<ColumnSpec> map_dictionary(const ArrowSchema* node, std::string name, bool nullable,
                                         std::string& err) {
    const char* index = node->format ? node->format : "";
    const char* value = node->dictionary->format ? node->dictionary->format : "";
    ColumnSpec s;
    s.name = std::move(name);
    s.nullable = nullable;
    if (std::strcmp(index, "c") == 0) { s.src_width = 1; s.sign_extend = true; }
    else if (std::strcmp(index, "C") == 0) { s.src_width = 1; }
    else if (std::strcmp(index, "s") == 0) { s.src_width = 2; s.sign_extend = true; }
    else if (std::strcmp(index, "S") == 0) { s.src_width = 2; }
    else if (std::strcmp(index, "i") == 0) { s.src_width = 4; s.sign_extend = true; }
    else if (std::strcmp(index, "I") == 0) { s.src_width = 4; }
    else if (std::strcmp(index, "l") == 0) { s.src_width = 8; s.sign_extend = true; }
    else if (std::strcmp(index, "L") == 0) { s.src_width = 8; }
    else {
        err = "column '" + s.name + "': dictionary index format " + index + " is not an integer type";
        return std::nullopt;
    }
    if (std::strcmp(value, "u") == 0 || std::strcmp(value, "U") == 0) {  // utf8 / large_utf8
        s.has_converted = true; s.converted = pq::ConvertedType::UTF8;
    } else if (std::strcmp(value, "z") == 0 || std::strcmp(value, "Z") == 0) {  // binary / large_binary
    } else {
        err = "column '" + s.name + "': dictionary of " + value + " values is not supported";
        return std::nullopt;
    }
    s.type = pq::Type::BYTE_ARRAY;
    s.extract = Extract::Dictionary;
    s.large_offsets = (value[0] == 'U' || value[0] == 'Z');
    return s;
}

// ---- nested schema flattening --------------------------------------------
//
// A record batch is a tree of struct groups and leaf columns. Parquet stores it
// as a pre-order list of SchemaElements (groups declare num_children) and one
// column chunk per leaf, where each leaf carries its full dotted path and a
// max definition level equal to the number of OPTIONAL nodes on its path.

struct SchemaNode {
    bool is_group = false;
    std::string name;
    bool optional = false;
    bool repeated = false;         // the repeated group of a LIST / MAP
    int num_children = 0;          // groups only
    bool list_group = false;       // the outer group of a LIST (converted / logical type LIST)
    bool map_group = false;        // the outer group of a MAP
    pq::Type type{};               // leaves only
    bool has_converted = false;
    pq::ConvertedType converted{};
    int type_length = 0;
};

// One Arrow node on a leaf's path, from the record batch's column down to the leaf.
enum class StepKind { Struct, List, LargeList, Map, Leaf };
struct PathStep {
    StepKind kind = StepKind::Leaf;
    bool optional = false;  // the Arrow node is nullable (its Parquet group / field is OPTIONAL)
    int child = 0;          // Struct: the child followed; Map: 0 = key, 1 = value; List: 0
    int rep_level = 0;      // List / Map: this list's repetition level (lists up to and including it)
};

struct LeafSpec {
    ColumnSpec col;
    std::vector<int> path_idx;          // child indices from the root to the leaf
    std::vector<std::string> path_names;
    std::vector<bool> path_optional;    // OPTIONAL flag per node on the path
    int max_def_level = 0;              // = count(path_optional == true) (+ one per list)
    int def_bit_width = 0;
    // Under a list or map: the leaf is shredded into repetition / definition levels (Dremel) by
    // walking `steps`; otherwise the row-per-value path above is used, unchanged.
    bool has_list = false;
    std::vector<PathStep> steps;
    int max_rep_level = 0;
    int rep_bit_width = 0;
};

// Recursively flatten a schema child (struct group, list, map or leaf). `idx/names/opt` already
// include this node; `steps` holds the path's Arrow nodes ABOVE this one; `name` is the node's
// Parquet name ("element" / "key" / "value" inside lists and maps) and `optional` its repetition.
// Appends to `nodes` (footer, pre-order) and, for leaves, to `leaves` (write order).
bool flatten_node(const ArrowSchema* node, const std::string& name, bool optional, std::vector<int> idx,
                  std::vector<std::string> names, std::vector<bool> opt, std::vector<PathStep> steps,
                  std::vector<SchemaNode>& nodes, std::vector<LeafSpec>& leaves, std::string& err) {
    const char* f = node->format != nullptr ? node->format : "";
    const auto nullable_child = [](const ArrowSchema* c) {
        return (c->flags & ARROW_FLAG_NULLABLE) != 0 || (c->format && std::strcmp(c->format, "n") == 0);
    };
    const int rep_above = steps.empty() ? 0 : [&] {
        int r = 0;
        for (const auto& st : steps) if (st.kind == StepKind::List || st.kind == StepKind::LargeList || st.kind == StepKind::Map) ++r;
        return r;
    }();
    if (std::strcmp(f, "+s") == 0) {
        SchemaNode g;
        g.is_group = true;
        g.name = name;
        g.optional = optional;
        g.num_children = static_cast<int>(node->n_children);
        nodes.push_back(g);
        for (std::int64_t i = 0; i < node->n_children; ++i) {
            const ArrowSchema* child = node->children[i];
            const bool child_null = nullable_child(child);
            auto idx2 = idx; idx2.push_back(static_cast<int>(i));
            auto names2 = names; names2.push_back(child->name ? child->name : "");
            auto opt2 = opt; opt2.push_back(child_null);
            auto steps2 = steps; steps2.push_back({StepKind::Struct, optional, static_cast<int>(i), 0});
            if (!flatten_node(child, child->name ? child->name : "", child_null, idx2, names2, opt2, steps2,
                              nodes, leaves, err)) return false;
        }
        return true;
    }
    const bool is_list = std::strcmp(f, "+l") == 0 || std::strcmp(f, "+L") == 0;
    const bool is_map = std::strcmp(f, "+m") == 0;
    if (is_list || is_map) {
        // Parquet's three-level layouts:
        //   <opt> group name (LIST) { repeated group list { <opt> element; } }
        //   <opt> group name (MAP)  { repeated group key_value { required key; <opt> value; } }
        if (node->n_children != 1 || node->children == nullptr) {
            err = "list / map '" + name + "' must have exactly one child";
            return false;
        }
        SchemaNode outer;
        outer.is_group = true;
        outer.name = name;
        outer.optional = optional;
        outer.num_children = 1;
        outer.list_group = is_list;
        outer.map_group = is_map;
        nodes.push_back(outer);
        const ArrowSchema* child = node->children[0];
        const int rep = rep_above + 1;
        if (is_list) {
            SchemaNode r;
            r.is_group = true;
            r.name = "list";
            r.repeated = true;
            r.num_children = 1;
            nodes.push_back(r);
            auto names2 = names; names2.push_back("list"); names2.push_back("element");
            auto steps2 = steps;
            steps2.push_back({f[1] == 'L' ? StepKind::LargeList : StepKind::List, optional, 0, rep});
            return flatten_node(child, "element", nullable_child(child), idx, names2, opt, steps2, nodes, leaves, err);
        }
        if (child->format == nullptr || std::strcmp(child->format, "+s") != 0 || child->n_children != 2) {
            err = "map '" + name + "' entries must be a struct of key and value";
            return false;
        }
        SchemaNode r;
        r.is_group = true;
        r.name = "key_value";
        r.repeated = true;
        r.num_children = 2;
        nodes.push_back(r);
        for (int i = 0; i < 2; ++i) {
            const ArrowSchema* kv = child->children[i];
            const char* kv_name = i == 0 ? "key" : "value";
            auto names2 = names; names2.push_back("key_value"); names2.push_back(kv_name);
            auto steps2 = steps; steps2.push_back({StepKind::Map, optional, i, rep});
            // Keys are REQUIRED in Parquet (and non-null in Arrow); values keep their nullability.
            if (!flatten_node(kv, kv_name, i == 0 ? false : nullable_child(kv), idx, names2, opt, steps2, nodes,
                              leaves, err)) return false;
        }
        return true;
    }
    // leaf
    std::optional<ColumnSpec> spec;
    if (node->dictionary != nullptr) {
        for (const PathStep& st : steps) {
            if (st.kind == StepKind::List || st.kind == StepKind::LargeList || st.kind == StepKind::Map) {
                err = "column '" + name + "': dictionary columns under a list or map are not supported";
                return false;
            }
        }
        spec = map_dictionary(node, name, optional, err);
    } else {
        spec = map_format(node->format, name, optional, err);
    }
    if (!spec) return false;
    SchemaNode ln;
    ln.name = spec->name; ln.optional = spec->nullable; ln.type = spec->type;
    ln.has_converted = spec->has_converted; ln.converted = spec->converted;
    ln.type_length = spec->type_length;
    nodes.push_back(ln);
    LeafSpec leaf;
    leaf.col = std::move(*spec);
    leaf.path_idx = std::move(idx);
    leaf.path_names = std::move(names);
    leaf.path_optional = opt;
    steps.push_back({StepKind::Leaf, leaf.col.nullable, 0, 0});
    int D = 0, R = 0;
    for (const auto& st : steps) {
        if (st.optional) ++D;
        if (st.kind == StepKind::List || st.kind == StepKind::LargeList || st.kind == StepKind::Map) {
            ++D;  // the repeated group: a non-empty list
            ++R;
        }
    }
    leaf.has_list = R > 0;
    if (leaf.has_list) leaf.steps = std::move(steps);
    leaf.max_def_level = D;
    leaf.max_rep_level = R;
    leaf.def_bit_width = dictionary_bit_width(static_cast<std::size_t>(D) + 1);
    leaf.rep_bit_width = dictionary_bit_width(static_cast<std::size_t>(R) + 1);
    leaves.push_back(std::move(leaf));
    return true;
}

// A top-level column of the record batch.
bool flatten_schema(const ArrowSchema* node, std::vector<int> idx, std::vector<std::string> names,
                    std::vector<bool> opt, std::vector<SchemaNode>& nodes, std::vector<LeafSpec>& leaves,
                    std::string& err) {
    const bool optional = opt.back();  // before opt is moved into the call
    return flatten_node(node, node->name ? node->name : "", optional, std::move(idx), std::move(names),
                        std::move(opt), {}, nodes, leaves, err);
}

// ---- Dremel shredding (leaves under a list or map) -------------------------
//
// One leaf's repetition and definition levels, and which positions of the leaf array hold its
// values, from a walk of the Arrow arrays on its path. Values come out in increasing position order
// (list offsets only grow), so `present` is the validity map the value builders already take; leaf
// positions under a null or empty list are never visited and stay out of it. Every node must have
// offset 0, and every list's offsets must stay within its child.
struct Shredded {
    std::vector<std::uint32_t> rep, def;
    std::vector<std::uint8_t> present;  // over the leaf array
    std::size_t present_count = 0;
};

class Shredder {
public:
    Shredder(const LeafSpec& leaf, Shredded& out) : leaf_(leaf), out_(out) {}

    bool row(const ArrowArray* column, std::int64_t e, std::string& err) { return walk(0, column, e, 0, 0, err); }

private:
    static bool valid(const ArrowArray* a, std::int64_t e) {
        if (a->null_count == 0 || a->n_buffers < 1 || a->buffers == nullptr || a->buffers[0] == nullptr) return true;
        const auto* bm = static_cast<const std::uint8_t*>(a->buffers[0]);
        return (bm[e >> 3] >> (e & 7)) & 1;
    }
    void emit(int r, int d) {
        out_.rep.push_back(static_cast<std::uint32_t>(r));
        out_.def.push_back(static_cast<std::uint32_t>(d));
    }
    bool fail(std::string& err, const char* what) {
        err = "column '" + leaf_.col.name + "': " + what;
        return false;
    }
    bool walk(std::size_t k, const ArrowArray* a, std::int64_t e, int r, int d, std::string& err) {
        const PathStep& st = leaf_.steps[k];
        if (a->offset != 0) return fail(err, "an array on the path has a non-zero offset (slices unsupported)");
        if (e < 0 || e >= a->length) return fail(err, "an index runs past an array on the path");
        if (st.optional) {
            const bool present = st.kind == StepKind::Leaf && leaf_.col.extract == Extract::Null ? false : valid(a, e);
            if (!present) {
                emit(r, d);
                return true;
            }
            ++d;
        } else if (a->null_count > 0 && !valid(a, e)) {
            return fail(err, "a null in a field that is not nullable");
        }
        switch (st.kind) {
            case StepKind::Leaf:
                emit(r, d);
                out_.present[static_cast<std::size_t>(e) >> 3] |= static_cast<std::uint8_t>(1u << (e & 7));
                ++out_.present_count;
                return true;
            case StepKind::Struct:
                if (a->children == nullptr || st.child >= a->n_children) return fail(err, "batch structure does not match the schema");
                return walk(k + 1, a->children[st.child], e, r, d, err);
            case StepKind::List:
            case StepKind::LargeList:
            case StepKind::Map: {
                if (a->n_buffers < 2 || a->buffers == nullptr || a->buffers[1] == nullptr || a->children == nullptr ||
                    a->n_children < 1)
                    return fail(err, "a list without offsets or child");
                std::int64_t s = 0, t = 0;
                if (st.kind == StepKind::LargeList) {
                    const auto* off = static_cast<const std::int64_t*>(a->buffers[1]);
                    s = off[e]; t = off[e + 1];
                } else {
                    const auto* off = static_cast<const std::int32_t*>(a->buffers[1]);
                    s = off[e]; t = off[e + 1];
                }
                const ArrowArray* child = a->children[0];
                if (st.kind == StepKind::Map) {
                    if (child->offset != 0 || child->children == nullptr || child->n_children != 2)
                        return fail(err, "map entries must be an offset-0 struct of key and value");
                    if (t > child->length) return fail(err, "map offsets run past its entries");
                    child = child->children[st.child];
                }
                if (s < 0 || t < s || t > child->length) return fail(err, "list offsets are out of order or past its child");
                if (s == t) {
                    emit(r, d);  // an empty list
                    return true;
                }
                for (std::int64_t j = s; j < t; ++j)
                    if (!walk(k + 1, child, j, j == s ? r : st.rep_level, d + 1, err)) return false;
                return true;
            }
        }
        return true;
    }

    const LeafSpec& leaf_;
    Shredded& out_;
};

// ---- per-chunk metadata captured while streaming pages --------------------

struct ColumnChunkMeta {
    pq::Type type{};
    std::vector<pq::Encoding> encodings;
    std::vector<std::string> path;  // path_in_schema (dotted column path)
    std::int64_t num_values = 0;
    std::int64_t total_uncompressed = 0;
    std::int64_t total_compressed = 0;
    std::int64_t data_page_offset = 0;
    std::int64_t dictionary_page_offset = 0;
    bool has_dictionary = false;
    std::int64_t file_offset = 0;
    // statistics (PLAIN-encoded min / max, Parquet's TYPE_ORDER)
    bool has_minmax = false;
    std::string min_value, max_value;
    std::int64_t null_count = 0;
};

struct RowGroupMeta {
    std::vector<ColumnChunkMeta> columns;
    std::int64_t num_rows = 0;
    std::int64_t total_byte_size = 0;
};

// ---- PLAIN body builders --------------------------------------------------

void append_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(v & 0xFF); out.push_back((v >> 8) & 0xFF);
    out.push_back((v >> 16) & 0xFF); out.push_back((v >> 24) & 0xFF);
}

// Arrow validity bitmap is LSB-first, 1 == valid. A null bitmap pointer means the
// column has no nulls (every value valid).
inline bool valid_bit(const std::uint8_t* validity, std::size_t i) {
    return validity == nullptr || ((validity[i >> 3] >> (i & 7)) & 1);
}

// PLAIN body. For an OPTIONAL column with nulls (`validity` non-null) only the
// present values are emitted, as Parquet requires; pass validity == nullptr for
// the REQUIRED / no-null fast path (a plain memcpy for fixed-width).
std::vector<std::uint8_t> build_plain_fixed(const ArrowArray& arr, const ColumnSpec& s,
                                            const std::uint8_t* validity) {
    const auto n = static_cast<std::size_t>(arr.length);
    const auto* src = static_cast<const std::uint8_t*>(arr.buffers[1]);
    std::vector<std::uint8_t> body;
    auto append_widened = [&](std::size_t i) {
        std::int32_t v = 0;
        if (s.src_width == 1) {
            v = s.sign_extend ? static_cast<std::int32_t>(static_cast<std::int8_t>(src[i]))
                              : static_cast<std::int32_t>(src[i]);
        } else {  // 2 bytes LE
            const std::uint16_t raw = static_cast<std::uint16_t>(src[2 * i]) |
                                      (static_cast<std::uint16_t>(src[2 * i + 1]) << 8);
            v = s.sign_extend ? static_cast<std::int32_t>(static_cast<std::int16_t>(raw))
                              : static_cast<std::int32_t>(raw);
        }
        append_le(body, static_cast<std::uint32_t>(v));
    };
    if (s.extract == Extract::MemcpyFixed) {
        const std::size_t w = static_cast<std::size_t>(s.src_width);
        if (validity == nullptr) {
            body.assign(src, src + n * w);  // fast path: byte-identical to Arrow
        } else {
            body.reserve(n * w);
            for (std::size_t i = 0; i < n; ++i)
                if (valid_bit(validity, i)) body.insert(body.end(), src + i * w, src + (i + 1) * w);
        }
    } else {  // WidenInt -> INT32
        body.reserve(n * 4);
        for (std::size_t i = 0; i < n; ++i)
            if (valid_bit(validity, i)) append_widened(i);
    }
    return body;
}

std::vector<std::uint8_t> build_plain_bool(const ArrowArray& arr, const std::uint8_t* validity) {
    // Arrow bool data is bit-packed LSB-first -- identical to Parquet PLAIN bool.
    const auto n = static_cast<std::size_t>(arr.length);
    const auto* src = static_cast<const std::uint8_t*>(arr.buffers[1]);
    if (validity == nullptr) {
        const std::size_t bytes = (n + 7) / 8;
        return std::vector<std::uint8_t>(src, src + bytes);
    }
    // Re-pack only the present bits, tightly, into a fresh LSB-first bitmap.
    std::vector<std::uint8_t> body;
    std::size_t out_bit = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!valid_bit(validity, i)) continue;
        if ((out_bit & 7) == 0) body.push_back(0);
        if ((src[i >> 3] >> (i & 7)) & 1) body.back() |= static_cast<std::uint8_t>(1u << (out_bit & 7));
        ++out_bit;
    }
    return body;
}

// Build the page body for a string/binary column, choosing between
// RLE_DICTIONARY and PLAIN BYTE_ARRAY encoding. Dictionary encoding wins when
// values repeat; it is pathological for high-cardinality columns (unique ids,
// free text), where the dictionary holds every value once *plus* an index per
// row. We build the dictionary, then compare its encoded size against a PLAIN
// (4-byte length + bytes per present value) layout and keep the smaller. When
// PLAIN wins `use_dictionary` is false and only `data_body` is populated.
struct ByteArrayPages {
    bool use_dictionary = true;
    pq::Encoding data_encoding = pq::Encoding::RLE_DICTIONARY;
    std::vector<std::uint8_t> dict_body;
    std::vector<std::uint8_t> data_body;
    std::size_t dict_size = 0;
    nanom::columnar::binary_stats stats;  // views into the Arrow data
};

// Encoding modes (N2PEncoding).
constexpr int kEncAuto = 0, kEncPlain = 1, kEncDelta = 2, kEncByteStreamSplit = 3;

ByteArrayPages build_byte_array_pages(const ArrowArray& arr, const ColumnSpec& s,
                                      const std::uint8_t* validity, int mode) {
    const auto n = static_cast<std::size_t>(arr.length);
    const auto* data = static_cast<const std::uint8_t*>(arr.buffers[2]);

    auto value_at = [&](std::size_t i) -> std::string_view {
        std::int64_t start = 0, end = 0;
        if (s.large_offsets) {
            const auto* off = static_cast<const std::int64_t*>(arr.buffers[1]);
            start = off[i]; end = off[i + 1];
        } else {
            const auto* off = static_cast<const std::int32_t*>(arr.buffers[1]);
            start = off[i]; end = off[i + 1];
        }
        return std::string_view(reinterpret_cast<const char*>(data + start),
                                static_cast<std::size_t>(end - start));
    };

    // Present rows only: nulls are carried by the def levels, so `present` /
    // `indices` may be shorter than `n`.
    std::vector<std::string_view> present;
    present.reserve(n);
    std::size_t value_bytes = 0;  // total bytes of present values (PLAIN payload)
    for (std::size_t i = 0; i < n; ++i) {
        if (!valid_bit(validity, i)) continue;
        const std::string_view v = value_at(i);
        present.push_back(v);
        value_bytes += v.size();
    }
    ByteArrayPages out;

    const auto plain_body = [&] {
        out.use_dictionary = false;
        out.data_encoding = pq::Encoding::PLAIN;
        out.data_body.reserve(4 * present.size() + value_bytes);
        for (std::string_view v : present) {
            append_le(out.data_body, static_cast<std::uint32_t>(v.size()));
            out.data_body.insert(out.data_body.end(), v.begin(), v.end());
        }
        return out;
    };
    // min / max over every value, unless a dictionary is built below (then over its distinct values:
    // the same answer, without comparing each row)
    if (mode == kEncPlain || mode == kEncDelta) out.stats = nanom::columnar::compute_binary_stats(present);
    if (mode == kEncPlain) return plain_body();
    if (mode == kEncDelta) {  // front coding: sorted / slowly changing strings shrink to their suffixes
        std::vector<std::byte> enc;
        if (!nanom::columnar::delta_prefix_encode(present, enc))
            throw std::length_error("a string longer than 2 GiB");
        out.use_dictionary = false;
        out.data_encoding = pq::Encoding::DELTA_BYTE_ARRAY;
        append_bytes(out.data_body, enc);
        return out;
    }

    // AUTO: dictionary (nanom's open-addressing string_dictionary) unless PLAIN is smaller
    nanom::columnar::string_dictionary dictionary;
    std::vector<std::uint32_t> indices;
    indices.reserve(present.size());
    for (std::string_view v : present) indices.push_back(dictionary.index_of(v));
    const auto dict = dictionary.values();
    out.stats = nanom::columnar::compute_binary_stats(dict);

    // Encoded size of the dictionary layout: dictionary page (4 + len per
    // distinct value) plus the RLE-encoded index stream (bit-width byte + body).
    std::size_t dict_body_bytes = 4 * dict.size();
    for (std::string_view v : dict) dict_body_bytes += v.size();
    const int bit_width = dictionary_bit_width(dict.size());
    auto idx_encoded = encode_rle_dictionary_indices(indices, bit_width);
    const std::size_t dict_total = dict_body_bytes + 1 + idx_encoded.size();
    // Encoded size of PLAIN: 4-byte length prefix + bytes for each present value.
    const std::size_t plain_total = 4 * present.size() + value_bytes;

    if (plain_total < dict_total) return plain_body();

    out.use_dictionary = true;
    out.dict_size = dict.size();
    out.dict_body.reserve(dict_body_bytes);
    for (std::string_view v : dict) {
        append_le(out.dict_body, static_cast<std::uint32_t>(v.size()));
        out.dict_body.insert(out.dict_body.end(), v.begin(), v.end());
    }
    out.data_body.push_back(static_cast<std::uint8_t>(bit_width));
    out.data_body.insert(out.data_body.end(), idx_encoded.begin(), idx_encoded.end());
    return out;
}

// An Arrow dictionary column. The Arrow dictionary is the Parquet dictionary, as it stands (every
// value, PLAIN, in Arrow order); the data page holds the indices of the present rows. Always
// RLE_DICTIONARY, whatever the N2PEncoding mode. Statistics cover the values the present rows use.
bool build_dictionary_pages(const ArrowArray& arr, const ColumnSpec& s, const std::uint8_t* validity,
                            ByteArrayPages& out, std::string& err) {
    auto fail = [&](const std::string& what) {
        err = "column '" + s.name + "': " + what;
        return false;
    };
    const ArrowArray* dict = arr.dictionary;
    if (dict == nullptr) return fail("dictionary column has no dictionary values");
    if (dict->offset != 0) return fail("dictionary values have a non-zero offset (slices unsupported)");
    if (dict->null_count > 0) return fail("dictionary values contain nulls");
    if (dict->n_buffers < 3 || dict->buffers == nullptr) return fail("dictionary values are missing buffers");
    const auto n_dict = static_cast<std::size_t>(dict->length);
    if (n_dict > 0 && dict->buffers[1] == nullptr) return fail("dictionary values are missing offsets");
    if (n_dict > UINT32_MAX) return fail("dictionary has more than 2^32 values");

    const auto* dict_data = static_cast<const std::uint8_t*>(dict->buffers[2]);
    std::vector<std::string_view> values;
    values.reserve(n_dict);
    for (std::size_t i = 0; i < n_dict; ++i) {
        std::int64_t start = 0, end = 0;
        if (s.large_offsets) {
            const auto* off = static_cast<const std::int64_t*>(dict->buffers[1]);
            start = off[i]; end = off[i + 1];
        } else {
            const auto* off = static_cast<const std::int32_t*>(dict->buffers[1]);
            start = off[i]; end = off[i + 1];
        }
        if (start < 0 || end < start) return fail("dictionary values have decreasing offsets");
        values.emplace_back(reinterpret_cast<const char*>(dict_data + start),
                            static_cast<std::size_t>(end - start));
    }

    // Indices of the present rows (nulls carry no index), range-checked against the dictionary.
    const auto n = static_cast<std::size_t>(arr.length);
    const auto* index_bytes = static_cast<const std::uint8_t*>(arr.buffers[1]);
    const int w = s.src_width;
    std::vector<std::uint32_t> indices;
    indices.reserve(n);
    std::vector<std::uint8_t> used(n_dict, 0);
    for (std::size_t i = 0; i < n; ++i) {
        if (!valid_bit(validity, i)) continue;
        std::uint64_t raw = 0;
        for (int b = 0; b < w; ++b) raw |= static_cast<std::uint64_t>(index_bytes[i * w + b]) << (8 * b);
        if (s.sign_extend && w < 8 && ((raw >> (8 * w - 1)) & 1)) raw |= ~((std::uint64_t{1} << (8 * w)) - 1);
        const auto v = static_cast<std::int64_t>(raw);  // unsigned 64-bit values above INT64_MAX go negative
        if (v < 0 || static_cast<std::uint64_t>(v) >= n_dict) {
            return fail("row " + std::to_string(i) + " has dictionary index " + std::to_string(v) +
                        ", outside the dictionary of " + std::to_string(n_dict) + " values");
        }
        used[static_cast<std::size_t>(v)] = 1;
        indices.push_back(static_cast<std::uint32_t>(v));
    }

    std::vector<std::string_view> used_values;
    for (std::size_t i = 0; i < n_dict; ++i)
        if (used[i]) used_values.push_back(values[i]);
    out.stats = nanom::columnar::compute_binary_stats(used_values);

    out.use_dictionary = true;
    out.data_encoding = pq::Encoding::RLE_DICTIONARY;
    out.dict_size = n_dict;
    out.dict_body.clear();
    out.dict_body.reserve(4 * n_dict);
    for (std::string_view v : values) {
        append_le(out.dict_body, static_cast<std::uint32_t>(v.size()));
        out.dict_body.insert(out.dict_body.end(), v.begin(), v.end());
    }
    const int bit_width = dictionary_bit_width(n_dict);
    out.data_body.clear();
    out.data_body.push_back(static_cast<std::uint8_t>(bit_width));
    const auto idx_encoded = encode_rle_dictionary_indices(indices, bit_width);
    out.data_body.insert(out.data_body.end(), idx_encoded.begin(), idx_encoded.end());
    return true;
}

// ---- statistics and fixed-width encodings ----------------------------------

template <class T>
std::string plain_bytes(T v) {
    std::string out(sizeof(T), '\0');
    std::memcpy(out.data(), &v, sizeof(T));
    return out;
}

// Chunk statistics (min / max in Parquet's TYPE_ORDER, PLAIN-encoded), computed from the typed
// Arrow buffer: unsigned columns compare as unsigned, floats follow the spec (NaN ignored, ±0
// normalized), narrow ints are reported as the INT32 they are stored as. `validity` marks the
// present rows (nullptr = all present).
void fixed_stats(const ArrowArray& arr, const ColumnSpec& s, const std::uint8_t* validity,
                 ColumnChunkMeta& c) {
    namespace col = nanom::columnar;
    const auto n = static_cast<std::size_t>(arr.length);
    if (s.extract == Extract::Null) return;
    const void* src = arr.buffers[1];
    const auto put = [&](auto st, auto widen) {
        if (!st.has_minmax) return;
        c.has_minmax = true;
        c.min_value = plain_bytes(widen(st.min));
        c.max_value = plain_bytes(widen(st.max));
    };
    const auto same = [](auto v) { return v; };
    const auto to_i32 = [](auto v) { return static_cast<std::int32_t>(v); };
    const bool is_unsigned = s.has_converted && (s.converted == pq::ConvertedType::UINT_8 ||
                                                 s.converted == pq::ConvertedType::UINT_16 ||
                                                 s.converted == pq::ConvertedType::UINT_32 ||
                                                 s.converted == pq::ConvertedType::UINT_64);
    switch (s.extract) {
        case Extract::Bool: {
            const auto* bits = static_cast<const std::uint8_t*>(src);
            bool any_true = false, any_false = false;
            for (std::size_t i = 0; i < n && !(any_true && any_false); ++i) {
                if (!valid_bit(validity, i)) continue;
                ((bits[i >> 3] >> (i & 7)) & 1) ? any_true = true : any_false = true;
            }
            if (any_true || any_false) {
                c.has_minmax = true;
                c.min_value.assign(1, any_false ? '\0' : '\1');
                c.max_value.assign(1, any_true ? '\1' : '\0');
            }
            return;
        }
        case Extract::WidenInt:
            if (s.src_width == 1) {
                if (s.sign_extend) put(col::compute_stats<std::int8_t>({static_cast<const std::int8_t*>(src), n}, validity, n), to_i32);
                else put(col::compute_stats<std::uint8_t>({static_cast<const std::uint8_t*>(src), n}, validity, n), to_i32);
            } else {
                if (s.sign_extend) put(col::compute_stats<std::int16_t>({static_cast<const std::int16_t*>(src), n}, validity, n), to_i32);
                else put(col::compute_stats<std::uint16_t>({static_cast<const std::uint16_t*>(src), n}, validity, n), to_i32);
            }
            return;
        case Extract::MemcpyFixed:
            switch (s.type) {
                case pq::Type::INT32:
                    if (is_unsigned) put(col::compute_stats<std::uint32_t>({static_cast<const std::uint32_t*>(src), n}, validity, n), same);
                    else put(col::compute_stats<std::int32_t>({static_cast<const std::int32_t*>(src), n}, validity, n), same);
                    return;
                case pq::Type::INT64:
                    if (is_unsigned) put(col::compute_stats<std::uint64_t>({static_cast<const std::uint64_t*>(src), n}, validity, n), same);
                    else put(col::compute_stats<std::int64_t>({static_cast<const std::int64_t*>(src), n}, validity, n), same);
                    return;
                case pq::Type::FLOAT:
                    put(col::compute_stats<float>({static_cast<const float*>(src), n}, validity, n), same);
                    return;
                case pq::Type::DOUBLE:
                    put(col::compute_stats<double>({static_cast<const double*>(src), n}, validity, n), same);
                    return;
                case pq::Type::FIXED_LEN_BYTE_ARRAY: {
                    const auto w = static_cast<std::size_t>(s.type_length);
                    const auto* b = static_cast<const char*>(src);
                    std::vector<std::string_view> present;
                    present.reserve(n);
                    for (std::size_t i = 0; i < n; ++i)
                        if (valid_bit(validity, i)) present.emplace_back(b + i * w, w);
                    const auto st = col::compute_binary_stats(present);
                    if (st.has_minmax) {
                        c.has_minmax = true;
                        c.min_value.assign(st.min);
                        c.max_value.assign(st.max);
                    }
                    return;
                }
                default:
                    return;
            }
        default:
            return;
    }
}

// Re-encode a dense PLAIN fixed-width body in the selected mode; returns the page encoding.
pq::Encoding encode_fixed_values(std::vector<std::uint8_t>& values, const ColumnSpec& s, int mode) {
    namespace col = nanom::columnar;
    std::vector<std::byte> enc;
    if (mode == kEncDelta && (s.type == pq::Type::INT32 || s.type == pq::Type::INT64)) {
        if (s.type == pq::Type::INT32) {
            std::vector<std::int32_t> v(values.size() / 4);
            if (!v.empty()) std::memcpy(v.data(), values.data(), v.size() * 4);
            col::delta_binary_packed_encode<std::int32_t>(v, enc);
        } else {
            std::vector<std::int64_t> v(values.size() / 8);
            if (!v.empty()) std::memcpy(v.data(), values.data(), v.size() * 8);
            col::delta_binary_packed_encode<std::int64_t>(v, enc);
        }
        values.clear();
        append_bytes(values, enc);
        return pq::Encoding::DELTA_BINARY_PACKED;
    }
    if (mode == kEncByteStreamSplit && (s.type == pq::Type::FLOAT || s.type == pq::Type::DOUBLE)) {
        const std::size_t w = s.type == pq::Type::FLOAT ? 4 : 8;
        col::byte_stream_split_encode(std::as_bytes(std::span(values)), w, values.size() / w, enc);
        values.clear();
        append_bytes(values, enc);
        return pq::Encoding::BYTE_STREAM_SPLIT;
    }
    return pq::Encoding::PLAIN;
}

// ---- page header serialization -------------------------------------------
//
// Page headers are nanom_formats::parquet::PageHeader values (the model parquet2nanoarrow reads),
// encoded by nanom into a stack buffer: no allocation per page, and a header that does not fit or
// a size beyond the wire's i32 is an error instead of a silently truncated field.

struct HeaderBytes {
    std::array<std::byte, 128> buf;  // a data / dictionary page header is < 40 bytes
    std::size_t size = 0;
    std::span<const std::uint8_t> bytes() const {
        return {reinterpret_cast<const std::uint8_t*>(buf.data()), size};
    }
};

std::int32_t page_size_i32(std::size_t n) {
    if (n > static_cast<std::size_t>(INT32_MAX))
        throw std::length_error("a page larger than 2 GiB (Parquet page sizes are i32)");
    return static_cast<std::int32_t>(n);
}

HeaderBytes encode_page_header(const pq::PageHeader& h) {
    HeaderBytes out;
    nanom::span_sink sink{out.buf};
    auto r = nanom::thrift_compact_encode(h, sink);
    if (!r) throw std::runtime_error(std::string("page header encoding failed: ") + r.error().what);
    out.size = *r;
    return out;
}

HeaderBytes data_page_header(std::size_t num_values, pq::Encoding encoding,
                             std::size_t uncompressed, std::size_t compressed) {
    pq::DataPageHeader d;
    d.num_values = page_size_i32(num_values);
    d.encoding = encoding;
    d.definition_level_encoding = pq::Encoding::RLE;
    d.repetition_level_encoding = pq::Encoding::RLE;
    pq::PageHeader h;
    h.type = pq::PageType::DATA_PAGE;
    h.uncompressed_page_size = page_size_i32(uncompressed);
    h.compressed_page_size = page_size_i32(compressed);
    h.data_page_header = d;
    return encode_page_header(h);
}

HeaderBytes dictionary_page_header(std::size_t num_values, std::size_t uncompressed,
                                   std::size_t compressed) {
    pq::DictionaryPageHeader d;
    d.num_values = page_size_i32(num_values);
    d.encoding = pq::Encoding::PLAIN;
    d.is_sorted = false;
    pq::PageHeader h;
    h.type = pq::PageType::DICTIONARY_PAGE;
    h.uncompressed_page_size = page_size_i32(uncompressed);
    h.compressed_page_size = page_size_i32(compressed);
    h.dictionary_page_header = d;
    return encode_page_header(h);
}

}  // namespace
}  // namespace n2p

// ---- writer object --------------------------------------------------------

// The S3 output of an s3:// path (implemented in s3_output.cpp, built with N2P_S3). Declared here, not in a
// header, so the single-header amalgamation needs nothing from it unless N2P_HAVE_S3 is defined.
#ifdef N2P_HAVE_S3
namespace n2p::s3 {
struct Sink;
Sink* open(const std::string& uri, std::string& error);  // null and `error` on failure
std::ostream& stream(Sink* sink);
bool commit(Sink* sink, std::string& error);              // publishes the object; consumes the sink
void discard(Sink* sink);                                 // publishes nothing; consumes the sink
}  // namespace n2p::s3
#endif

struct N2PWriter {
    std::ofstream file;               // a local path
    std::ostream* out = nullptr;      // the open output (file or S3 stream); null while not open
#ifdef N2P_HAVE_S3
    n2p::s3::Sink* s3 = nullptr;      // an s3:// path
#endif
    std::string path;
    std::int64_t offset = 0;
    n2p::pq::CompressionCodec codec = n2p::pq::CompressionCodec::ZSTD;
    int encoding = 0;  // N2PEncoding
    bool schema_locked = false;
    std::vector<n2p::SchemaNode> schema_nodes;  // pre-order, for the footer schema
    std::vector<n2p::LeafSpec> leaves;          // one column chunk per leaf
    int top_children = 0;                        // direct children of the root struct
    std::vector<n2p::RowGroupMeta> row_groups;
    std::int64_t total_rows = 0;
    bool footer_written = false;
    std::string last_error;
};

namespace n2p {
namespace {

constexpr char kMagic[4] = {'P', 'A', 'R', '1'};

void write_bytes(N2PWriter& w, std::span<const std::uint8_t> bytes) {
    w.out->write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    w.offset += static_cast<std::int64_t>(bytes.size());
}

// Emit one page: header bytes followed by the compressed body. Returns
// {bytes_on_disk, uncompressed_total} where each total includes the page header,
// matching ColumnMetaData's total_*_size semantics.
struct PageBytes { std::int64_t on_disk; std::int64_t uncompressed; };

PageBytes emit_page(N2PWriter& w, const HeaderBytes& hdr,
                    const std::vector<std::uint8_t>& compressed_body,
                    std::size_t uncompressed_body) {
    const auto header = hdr.bytes();
    write_bytes(w, header);
    write_bytes(w, compressed_body);
    return {static_cast<std::int64_t>(header.size() + compressed_body.size()),
            static_cast<std::int64_t>(header.size() + uncompressed_body)};
}

// Validate that a child array is a plain, non-null, offset-0 column we can map.
bool validate_child(const ArrowArray& child, const ColumnSpec& s,
                    std::int64_t expected_rows, std::string& err) {
    if (child.length != expected_rows) {
        err = "column '" + s.name + "' length does not match the record batch";
        return false;
    }
    if (child.offset != 0) {
        err = "column '" + s.name + "' has a non-zero array offset (slices unsupported)";
        return false;
    }
    if (child.null_count > 0 && !s.nullable) {
        err = "column '" + s.name + "' contains nulls but its schema is not nullable";
        return false;
    }
    if (s.extract == Extract::Null) return true;  // null type carries no buffers
    const std::int64_t need = (s.extract == Extract::ByteArray) ? 3 : 2;
    if (child.n_buffers < need || child.buffers == nullptr) {
        err = "column '" + s.name + "' is missing required buffers";
        return false;
    }
    if (s.extract == Extract::Dictionary && child.dictionary == nullptr) {
        err = "column '" + s.name + "' is dictionary-typed but its array has no dictionary";
        return false;
    }
    return true;
}

// The footer: a pq::FileMetaData built from the writer's state and encoded by nanom. Strings are
// views into the writer's schema / chunk records; lists are list<E>::of views over the vectors
// below, which own the elements until encoding is done. Nothing is copied twice.
pq::SchemaElement schema_element(const SchemaNode& s) {
    pq::SchemaElement e;
    e.repetition_type = s.repeated   ? pq::FieldRepetitionType::REPEATED
                        : s.optional ? pq::FieldRepetitionType::OPTIONAL
                                     : pq::FieldRepetitionType::REQUIRED;
    e.name = std::string_view(s.name);
    if (s.is_group) {
        // A group (struct) has no physical type; it declares num_children.
        e.num_children = s.num_children;
        if (s.list_group || s.map_group) {
            e.converted_type = s.list_group ? pq::ConvertedType::LIST : pq::ConvertedType::MAP;
            pq::LogicalType lt;
            if (s.list_group) lt.LIST = nanom::empty_struct{};
            else lt.MAP = nanom::empty_struct{};
            e.logicalType = lt;
        }
    } else {
        e.type = s.type;
        if (s.type == pq::Type::FIXED_LEN_BYTE_ARRAY) e.type_length = s.type_length;
        if (s.has_converted) e.converted_type = s.converted;
    }
    return e;
}

bool serialize_footer(const N2PWriter& w, std::vector<std::byte>& out, std::string& err) {
    std::vector<pq::SchemaElement> schema;
    schema.reserve(w.schema_nodes.size() + 1);
    {
        // root schema element: name + num_children only (no type/repetition).
        pq::SchemaElement root;
        root.name = std::string_view("schema");
        root.num_children = w.top_children;
        schema.push_back(root);
    }
    for (const auto& s : w.schema_nodes) schema.push_back(schema_element(s));

    std::size_t n_chunks = 0;
    for (const auto& rg : w.row_groups) n_chunks += rg.columns.size();
    std::vector<std::vector<std::string_view>> paths;  // path_in_schema per chunk
    std::vector<std::vector<pq::ColumnChunk>> chunks;  // columns per row group
    std::vector<pq::RowGroup> row_groups;
    paths.reserve(n_chunks);
    chunks.reserve(w.row_groups.size());
    row_groups.reserve(w.row_groups.size());
    for (const auto& rg : w.row_groups) {
        auto& cols = chunks.emplace_back();
        cols.reserve(rg.columns.size());
        for (const auto& c : rg.columns) {
            auto& path = paths.emplace_back(c.path.begin(), c.path.end());
            pq::ColumnMetaData m;
            m.type = c.type;
            m.encodings = nanom::list<pq::Encoding>::of(c.encodings);
            m.path_in_schema = nanom::list<std::string_view>::of(path);
            m.codec = w.codec;
            m.num_values = c.num_values;
            m.total_uncompressed_size = c.total_uncompressed;
            m.total_compressed_size = c.total_compressed;
            m.data_page_offset = c.data_page_offset;
            if (c.has_dictionary) m.dictionary_page_offset = c.dictionary_page_offset;
            pq::Statistics st;
            st.null_count = c.null_count;
            if (c.has_minmax) {
                st.min_value = nanom::bytes(std::as_bytes(std::span(c.min_value)));
                st.max_value = nanom::bytes(std::as_bytes(std::span(c.max_value)));
            }
            m.statistics = st;
            pq::ColumnChunk cc;
            cc.file_offset = c.file_offset;
            cc.meta_data = m;
            cols.push_back(cc);
        }
        pq::RowGroup g;
        g.columns = nanom::list<pq::ColumnChunk>::of(cols);
        g.total_byte_size = rg.total_byte_size;
        g.num_rows = rg.num_rows;
        row_groups.push_back(g);
    }

    // every column's statistics use the type-defined order (signed / unsigned / float rules)
    pq::ColumnOrder type_order;
    type_order.TYPE_ORDER = nanom::empty_struct{};
    const std::vector<pq::ColumnOrder> orders(w.leaves.size(), type_order);

    pq::FileMetaData f;
    f.version = 1;
    f.schema = nanom::list<pq::SchemaElement>::of(schema);
    f.num_rows = w.total_rows;
    f.row_groups = nanom::list<pq::RowGroup>::of(row_groups);
    f.created_by = std::string_view("nanoarrow2parquet");
    f.column_orders = nanom::list<pq::ColumnOrder>::of(orders);
    auto r = nanom::thrift_compact_encode(f, out);
    if (!r) {
        err = std::string("footer encoding failed: ") + r.error().what + " (in " +
              std::string(r.error().message) + "." + std::string(r.error().field) + ")";
        return false;
    }
    return true;
}

// One column chunk's pages: [dictionary page,] data page. `level_prefix` is the data page's leading
// repetition / definition levels (empty for a REQUIRED column outside any list), `num_levels` the
// page's value count including nulls, `validity` which entries of `arr` are values.
// Returns false (with `err`) before writing anything for this leaf when its values are invalid.
bool write_leaf_pages(N2PWriter& w, const ArrowArray& arr, const ColumnSpec& s, const std::uint8_t* value_validity,
                      const std::vector<std::uint8_t>& level_prefix, std::size_t num_levels, bool has_levels,
                      ColumnChunkMeta& c, std::string& err) {
    const ArrowArray* child = &arr;
    if (s.extract == Extract::ByteArray || s.extract == Extract::Dictionary) {
        ByteArrayPages pages;
        if (s.extract == Extract::Dictionary) {
            if (!build_dictionary_pages(*child, s, value_validity, pages, err)) return false;
        } else {
            pages = build_byte_array_pages(*child, s, value_validity, w.encoding);
        }
        if (pages.stats.has_minmax) {
            c.has_minmax = true;
            c.min_value.assign(pages.stats.min);
            c.max_value.assign(pages.stats.max);
        }
        if (pages.use_dictionary) {
            // dictionary page
            auto dict_comp = compress_page(pages.dict_body, w.codec);
            auto dict_hdr = dictionary_page_header(
                pages.dict_size, pages.dict_body.size(), dict_comp.size());
            c.dictionary_page_offset = w.offset;
            c.has_dictionary = true;
            PageBytes dp = emit_page(w, dict_hdr, dict_comp, pages.dict_body.size());
            // data page (RLE_DICTIONARY), def levels first.
            std::vector<std::uint8_t> data_body = level_prefix;
            data_body.insert(data_body.end(), pages.data_body.begin(), pages.data_body.end());
            auto data_comp = compress_page(data_body, w.codec);
            auto data_hdr = data_page_header(
                num_levels, pq::Encoding::RLE_DICTIONARY,
                data_body.size(), data_comp.size());
            c.data_page_offset = w.offset;
            PageBytes vp = emit_page(w, data_hdr, data_comp, data_body.size());
            c.total_uncompressed = dp.uncompressed + vp.uncompressed;
            c.total_compressed = dp.on_disk + vp.on_disk;
            c.encodings = {pq::Encoding::PLAIN, pq::Encoding::RLE_DICTIONARY};
            if (has_levels) c.encodings.push_back(pq::Encoding::RLE);
        } else {
            // PLAIN / DELTA_BYTE_ARRAY data page, def levels first.
            std::vector<std::uint8_t> data_body = level_prefix;
            data_body.insert(data_body.end(), pages.data_body.begin(), pages.data_body.end());
            auto data_comp = compress_page(data_body, w.codec);
            auto data_hdr = data_page_header(
                num_levels, pages.data_encoding,
                data_body.size(), data_comp.size());
            c.data_page_offset = w.offset;
            PageBytes vp = emit_page(w, data_hdr, data_comp, data_body.size());
            c.total_uncompressed = vp.uncompressed;
            c.total_compressed = vp.on_disk;
            c.encodings = {pages.data_encoding};
            if (has_levels) c.encodings.push_back(pq::Encoding::RLE);
        }
    } else {
        std::vector<std::uint8_t> body = level_prefix;
        pq::Encoding enc = pq::Encoding::PLAIN;
        fixed_stats(*child, s, value_validity, c);
        if (s.extract == Extract::Bool) {
            auto v = build_plain_bool(*child, value_validity);
            body.insert(body.end(), v.begin(), v.end());
        } else if (s.extract != Extract::Null) {  // Null type: no values
            auto v = build_plain_fixed(*child, s, value_validity);
            enc = encode_fixed_values(v, s, w.encoding);
            body.insert(body.end(), v.begin(), v.end());
        }
        auto comp = compress_page(body, w.codec);
        auto hdr = data_page_header(
            num_levels, enc,
            body.size(), comp.size());
        c.data_page_offset = w.offset;
        PageBytes vp = emit_page(w, hdr, comp, body.size());
        c.total_uncompressed = vp.uncompressed;
        c.total_compressed = vp.on_disk;
        c.encodings = {enc};
        if (has_levels) c.encodings.push_back(pq::Encoding::RLE);
    }
    return true;
}

// A leaf under a list or map: shred the batch into levels, then write its pages like any other.
int write_list_leaf(N2PWriter& w, const LeafSpec& leaf, const ArrowArray* batch, RowGroupMeta& rg) {
    const ColumnSpec& s = leaf.col;
    // The leaf array: follow the path's first entries (positions are checked by the shredder).
    const ArrowArray* cur = batch;
    if (cur->children == nullptr || leaf.path_idx[0] >= cur->n_children) {
        w.last_error = "batch structure does not match the schema";
        return N2P_INVALID_ARGUMENT;
    }
    const ArrowArray* column = cur->children[leaf.path_idx[0]];
    cur = column;
    for (const PathStep& st : leaf.steps) {
        if (st.kind == StepKind::Leaf) break;
        const ArrowArray* next = nullptr;
        if (cur->children != nullptr && cur->n_children >= 1) {
            if (st.kind == StepKind::Struct) {
                if (st.child < cur->n_children) next = cur->children[st.child];
            } else if (st.kind == StepKind::Map) {
                const ArrowArray* entries = cur->children[0];
                if (entries->children != nullptr && entries->n_children == 2) next = entries->children[st.child];
            } else {
                next = cur->children[0];
            }
        }
        if (next == nullptr) {
            w.last_error = "batch structure does not match the schema";
            return N2P_INVALID_ARGUMENT;
        }
        cur = next;
    }
    const ArrowArray* leaf_arr = cur;
    std::string err;
    if (!validate_child(*leaf_arr, s, leaf_arr->length, err)) {
        w.last_error = err;
        return N2P_INVALID_ARGUMENT;
    }
    Shredded sh;
    sh.present.assign(static_cast<std::size_t>((leaf_arr->length + 7) / 8), 0);
    const std::size_t rows = static_cast<std::size_t>(batch->length);
    sh.rep.reserve(rows);
    sh.def.reserve(rows);
    Shredder shred(leaf, sh);
    for (std::int64_t e = 0; e < batch->length; ++e) {
        if (!shred.row(column, e, err)) {
            w.last_error = err;
            return N2P_INVALID_ARGUMENT;
        }
    }
    std::vector<std::uint8_t> level_prefix = encode_definition_levels(sh.rep, leaf.rep_bit_width);
    const auto def_bytes = encode_definition_levels(sh.def, leaf.def_bit_width);
    level_prefix.insert(level_prefix.end(), def_bytes.begin(), def_bytes.end());
    const std::uint8_t* value_validity =
        sh.present_count < static_cast<std::size_t>(leaf_arr->length) ? sh.present.data() : nullptr;

    ColumnChunkMeta c;
    c.type = s.type;
    c.path = leaf.path_names;
    c.num_values = static_cast<std::int64_t>(sh.def.size());
    c.file_offset = w.offset;
    c.null_count = static_cast<std::int64_t>(sh.def.size() - sh.present_count);
    if (!write_leaf_pages(w, *leaf_arr, s, value_validity, level_prefix, sh.def.size(), true, c, err)) {
        w.last_error = err;
        return N2P_INVALID_ARGUMENT;
    }
    rg.total_byte_size += c.total_uncompressed;
    rg.columns.push_back(std::move(c));
    return N2P_OK;
}

int write_one_batch(N2PWriter& w, const ArrowSchema* schema, const ArrowArray* batch) {
    if (schema == nullptr || batch == nullptr) {
        w.last_error = "schema and batch must be non-null";
        return N2P_INVALID_ARGUMENT;
    }
    if (schema->format == nullptr || std::strcmp(schema->format, "+s") != 0) {
        w.last_error = "top-level schema must be a struct (record batch)";
        return N2P_INVALID_ARGUMENT;
    }
    if (static_cast<int>(schema->n_children) == 0) {
        w.last_error = "record batch has no columns";
        return N2P_INVALID_ARGUMENT;
    }
    if (batch->n_children != schema->n_children) {
        w.last_error = "batch child count does not match schema";
        return N2P_INVALID_ARGUMENT;
    }

    // Flatten the (possibly nested) schema into leaf columns on the first batch.
    if (!w.schema_locked) {
        std::vector<SchemaNode> nodes;
        std::vector<LeafSpec> leaves;
        for (std::int64_t i = 0; i < schema->n_children; ++i) {
            const ArrowSchema* child = schema->children[i];
            const bool child_null = (child->flags & ARROW_FLAG_NULLABLE) != 0 ||
                                    (child->format && std::strcmp(child->format, "n") == 0);
            std::string err;
            if (!flatten_schema(child, {static_cast<int>(i)},
                                {child->name ? child->name : ""}, {child_null},
                                nodes, leaves, err)) {
                w.last_error = err;
                return N2P_UNSUPPORTED_TYPE;
            }
        }
        if (leaves.empty()) {
            w.last_error = "record batch has no leaf columns";
            return N2P_INVALID_ARGUMENT;
        }
        w.schema_nodes = std::move(nodes);
        w.leaves = std::move(leaves);
        w.top_children = static_cast<int>(schema->n_children);
        w.schema_locked = true;
    } else if (static_cast<int>(schema->n_children) != w.top_children) {
        w.last_error = "batch schema is incompatible with the first batch";
        return N2P_INVALID_ARGUMENT;
    }

    RowGroupMeta rg;
    rg.num_rows = batch->length;
    const auto n = static_cast<std::size_t>(batch->length);

    try {
        for (const LeafSpec& leaf : w.leaves) {
            if (leaf.has_list) {
                const int status = write_list_leaf(w, leaf, batch, rg);
                if (status != N2P_OK) return status;
                continue;
            }
            // Walk the array tree to the leaf, capturing each node's array (used
            // for definition levels at every OPTIONAL node on the path).
            std::vector<const ArrowArray*> nodes_arr;
            nodes_arr.reserve(leaf.path_idx.size());
            const ArrowArray* cur = batch;
            for (const int ci : leaf.path_idx) {
                if (cur->children == nullptr || ci >= cur->n_children) {
                    w.last_error = "batch structure does not match the schema";
                    return N2P_INVALID_ARGUMENT;
                }
                cur = cur->children[ci];
                nodes_arr.push_back(cur);
            }
            const ColumnSpec& s = leaf.col;
            const ArrowArray* child = nodes_arr.back();
            std::string err;
            if (!validate_child(*child, s, batch->length, err)) {
                w.last_error = err;
                return N2P_INVALID_ARGUMENT;
            }

            ColumnChunkMeta c;
            c.type = s.type;
            c.path = leaf.path_names;
            c.num_values = batch->length;
            c.file_offset = w.offset;

            // Definition levels (max level = number of OPTIONAL nodes on the path).
            // For each row, walk the path and count present OPTIONAL nodes until the
            // first null; a value is stored only when all of them are present.
            const int D = leaf.max_def_level;
            std::vector<std::uint8_t> def_prefix;
            std::vector<std::uint8_t> present_map;
            const std::uint8_t* value_validity = nullptr;
            if (D > 0) {
                std::vector<std::uint32_t> def(D > 1 ? n : 0);  // max level 1: the bitmap IS the levels
                present_map.assign((n + 7) / 8, 0);
                std::size_t present_count = 0;
                const bool null_leaf = (s.extract == Extract::Null);
                for (std::size_t i = 0; i < n; ++i) {
                    int d = 0;
                    bool present_all = true;
                    for (std::size_t k = 0; k < nodes_arr.size(); ++k) {
                        if (!leaf.path_optional[k]) continue;  // REQUIRED: always present
                        const ArrowArray* a = nodes_arr[k];
                        const bool is_leaf = (k + 1 == nodes_arr.size());
                        const auto* val = (a->n_buffers > 0)
                            ? static_cast<const std::uint8_t*>(a->buffers[0]) : nullptr;
                        const bool present = (is_leaf && null_leaf) ? false : valid_bit(val, i);
                        if (!present) { present_all = false; break; }
                        ++d;
                    }
                    if (D > 1) def[i] = static_cast<std::uint32_t>(d);
                    if (present_all && d == D) {
                        present_map[i >> 3] |= static_cast<std::uint8_t>(1u << (i & 7));
                        ++present_count;
                    }
                }
                def_prefix = D == 1 ? encode_definition_levels_bitmap(present_map.data(), n)
                                    : encode_definition_levels(def, leaf.def_bit_width);
                if (present_count < n) value_validity = present_map.data();
                c.null_count = static_cast<std::int64_t>(n - present_count);
            }

            if (!write_leaf_pages(w, *child, s, value_validity, def_prefix, n, D > 0, c, err)) {
                w.last_error = err;
                return N2P_INVALID_ARGUMENT;
            }
            rg.total_byte_size += c.total_uncompressed;
            rg.columns.push_back(std::move(c));
        }
    } catch (const std::exception& e) {
        w.last_error = std::string("page compression failed: ") + e.what();
        return N2P_IO_ERROR;
    }

    w.row_groups.push_back(std::move(rg));
    w.total_rows += batch->length;
    if (!w.out->good()) {
        w.last_error = "I/O error while writing column data";
        return N2P_IO_ERROR;
    }
    return N2P_OK;
}

}  // namespace
}  // namespace n2p

// ---- public C ABI ---------------------------------------------------------

extern "C" {

int n2p_writer_open(N2PWriter** out, const char* path) {
    if (out == nullptr || path == nullptr) {
        return N2P_INVALID_ARGUMENT;
    }
    auto* w = new N2PWriter();
    w->path = path;
    if (std::string_view(path).starts_with("s3://")) {
#ifdef N2P_HAVE_S3
        std::string err;
        w->s3 = n2p::s3::open(path, err);
        if (w->s3 == nullptr) {
            w->last_error = err;
            *out = w;
            return N2P_IO_ERROR;
        }
        w->out = &n2p::s3::stream(w->s3);
#else
        w->last_error = std::string("built without S3 support (configure with -DN2P_S3=ON): ") + path;
        *out = w;
        return N2P_IO_ERROR;
#endif
    } else {
        w->file.open(path, std::ios::binary | std::ios::trunc);
        if (!w->file.is_open()) {
            w->last_error = std::string("cannot open output file: ") + path;
            *out = w;  // hand back so the caller can read the error, then close
            return N2P_IO_ERROR;
        }
        w->out = &w->file;
    }
    n2p::write_bytes(*w, std::span<const std::uint8_t>(
                             reinterpret_cast<const std::uint8_t*>(n2p::kMagic), 4));
    *out = w;
    return N2P_OK;
}

int n2p_writer_set_codec(N2PWriter* w, N2PCodec codec) {
    if (w == nullptr) {
        return N2P_INVALID_ARGUMENT;
    }
    switch (codec) {
        case N2P_CODEC_ZSTD: w->codec = n2p::pq::CompressionCodec::ZSTD; return N2P_OK;
        case N2P_CODEC_UNCOMPRESSED: w->codec = n2p::pq::CompressionCodec::UNCOMPRESSED; return N2P_OK;
    }
    w->last_error = "unknown codec";
    return N2P_INVALID_ARGUMENT;
}

int n2p_writer_set_encoding(N2PWriter* w, N2PEncoding encoding) {
    if (w == nullptr) {
        return N2P_INVALID_ARGUMENT;
    }
    switch (encoding) {
        case N2P_ENCODING_AUTO:
        case N2P_ENCODING_PLAIN:
        case N2P_ENCODING_DELTA:
        case N2P_ENCODING_BYTE_STREAM_SPLIT:
            w->encoding = static_cast<int>(encoding);
            return N2P_OK;
    }
    w->last_error = "unknown encoding";
    return N2P_INVALID_ARGUMENT;
}

int n2p_writer_write_batch(N2PWriter* w, const struct ArrowSchema* schema,
                           const struct ArrowArray* batch) {
    if (w == nullptr) {
        return N2P_INVALID_ARGUMENT;
    }
    if (w->out == nullptr) {
        w->last_error = "writer is not open";
        return N2P_IO_ERROR;
    }
    return n2p::write_one_batch(*w, schema, batch);
}

int n2p_writer_close(N2PWriter* w) {
    if (w == nullptr) {
        return N2P_INVALID_ARGUMENT;
    }
    int status = N2P_OK;
    if (w->out != nullptr && !w->footer_written) {
        std::vector<std::byte> footer;
        std::string err;
        if (!n2p::serialize_footer(*w, footer, err) || footer.size() > UINT32_MAX) {
            // the file is left without a footer: unreadable, never wrong
            w->last_error = err.empty() ? "footer larger than 4 GiB" : err;
            status = N2P_IO_ERROR;
        } else {
            n2p::write_bytes(*w, std::span<const std::uint8_t>(
                                     reinterpret_cast<const std::uint8_t*>(footer.data()), footer.size()));
            std::uint32_t len = static_cast<std::uint32_t>(footer.size());
            std::uint8_t le[4] = {static_cast<std::uint8_t>(len & 0xFF),
                                  static_cast<std::uint8_t>((len >> 8) & 0xFF),
                                  static_cast<std::uint8_t>((len >> 16) & 0xFF),
                                  static_cast<std::uint8_t>((len >> 24) & 0xFF)};
            n2p::write_bytes(*w, std::span<const std::uint8_t>(le, 4));
            n2p::write_bytes(*w, std::span<const std::uint8_t>(
                                     reinterpret_cast<const std::uint8_t*>(n2p::kMagic), 4));
        }
        w->footer_written = true;
        w->out->flush();
        if (!w->out->good()) {
            status = N2P_IO_ERROR;
        }
#ifdef N2P_HAVE_S3
        if (w->s3 != nullptr) {
            // An S3 object is published only when the file is complete: a failed close leaves nothing behind.
            if (status == N2P_OK) {
                std::string err;
                if (!n2p::s3::commit(w->s3, err)) {  // consumes the sink
                    w->last_error = err;
                    status = N2P_IO_ERROR;
                }
            } else {
                n2p::s3::discard(w->s3);
            }
            w->s3 = nullptr;
        } else
#endif
        {
            w->file.close();
        }
        w->out = nullptr;
    }
#ifdef N2P_HAVE_S3
    if (w->s3 != nullptr) {  // never closed with a footer: the object is never published
        n2p::s3::discard(w->s3);
        w->s3 = nullptr;
    }
#endif
    delete w;
    return status;
}

const char* n2p_writer_last_error(const N2PWriter* w) {
    return (w != nullptr) ? w->last_error.c_str() : "";
}

int n2p_write_file(const char* path, const struct ArrowSchema* schema,
                   const struct ArrowArray* batch, char* err, size_t err_len) {
    auto fail = [&](N2PWriter* w, int status) {
        if (err != nullptr && err_len > 0 && w != nullptr) {
            std::snprintf(err, err_len, "%s", w->last_error.c_str());
        }
        return status;
    };

    N2PWriter* w = nullptr;
    int status = n2p_writer_open(&w, path);
    if (status != N2P_OK) {
        int s = fail(w, status);
        n2p_writer_close(w);
        return s;
    }
    status = n2p_writer_write_batch(w, schema, batch);
    if (status != N2P_OK) {
        int s = fail(w, status);
        n2p_writer_close(w);
        return s;
    }
    status = n2p_writer_close(w);
    // Note: w is freed by close(); the error (if any) was already consumed above.
    return status;
}

}  // extern "C"
