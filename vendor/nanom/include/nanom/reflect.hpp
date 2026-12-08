// SPDX-License-Identifier: Apache-2.0
// nanom/reflect.hpp — struct reflection & typed parsing (beyond nom, still "parse into your struct").
// fixed_string, the wire field types (be<>/le<>/ubits<>/ibits<>), the describe<T> seam
// (describe/Described/detail::fld/for_each_field), compile-time wire traits & layout, and the two
// struct parsers strct<T>() (by value) and overlay<T>()/view<T> (zero-copy, decode on access).
// The describe<T> seam has two interchangeable providers, included at the END of this header
// (outside namespace nanom): nanom26.hpp (C++26 P2996 reflection, macro-free) and describe_macro.hpp
// (the NANOM_DESCRIBE registration macro).
#ifndef NANOM_REFLECT_HPP_INCLUDED
#define NANOM_REFLECT_HPP_INCLUDED

#include "nom.hpp"

namespace nanom {

// fixed_string is defined in nom.hpp (shared by tag<"LIT">() and view::get<"field">()).

// ---------------------------------------------------------------------------
// 16. wire field types — endianness and bit width live in the TYPE
// ---------------------------------------------------------------------------

namespace detail {
template <class A, class B>
NANOM_HD constexpr bool wire_eq(A a, B b) noexcept {
  if constexpr (std::is_integral_v<A> && std::is_integral_v<B> &&
                !std::is_same_v<A, bool> && !std::is_same_v<B, bool> &&
                !std::is_same_v<A, char> && !std::is_same_v<B, char>) {
    return std::cmp_equal(a, b);
  } else {
    return a == b;
  }
}
template <class A, class B>
NANOM_HD constexpr auto wire_cmp(A a, B b) noexcept {
  if constexpr (std::is_integral_v<A> && std::is_integral_v<B> &&
                !std::is_same_v<A, bool> && !std::is_same_v<B, bool> &&
                !std::is_same_v<A, char> && !std::is_same_v<B, char>) {
    return std::cmp_less(a, b)    ? std::strong_ordering::less
         : std::cmp_greater(a, b) ? std::strong_ordering::greater
                                  : std::strong_ordering::equal;
  } else {
    return a <=> b;
  }
}
}  // namespace detail

/// be<T> / le<T> — an explicitly big/little-endian wire scalar. Stored as raw
/// bytes (alignment 1, packing-safe); converts to/from host order on access.
/// Mixing be<> and le<> fields in one struct is fine.
template <class T, std::endian E>
  requires(std::integral<T> || std::floating_point<T>)
struct endian_scalar {
  using value_type = T;
  static constexpr std::endian order = E;
  std::array<std::byte, sizeof(T)> raw{};

  constexpr endian_scalar() = default;
  constexpr endian_scalar(T v) { set(v); }

  NANOM_HD constexpr T get() const {
    using U = detail::uint_for_bytes<sizeof(T)>;
    U u = 0;
    if constexpr (E == std::endian::big)
      for (std::size_t i = 0; i < sizeof(T); ++i) u = U(u << 8) | std::uint8_t(raw[i]);
    else
      for (std::size_t i = 0; i < sizeof(T); ++i) u |= U(U(std::uint8_t(raw[i])) << (8 * i));
    if constexpr (std::floating_point<T>) return std::bit_cast<T>(u);
    else                                  return std::bit_cast<T>(U(u));
  }
  NANOM_HD constexpr void set(T v) {
    using U = detail::uint_for_bytes<sizeof(T)>;
    U u = std::bit_cast<U>(v);
    if constexpr (E == std::endian::big)
      for (std::size_t i = 0; i < sizeof(T); ++i)
        raw[i] = std::byte((u >> (8 * (sizeof(T) - 1 - i))) & 0xff);
    else
      for (std::size_t i = 0; i < sizeof(T); ++i) raw[i] = std::byte((u >> (8 * i)) & 0xff);
  }
  NANOM_HD constexpr operator T() const { return get(); }

  NANOM_HD friend constexpr bool operator==(endian_scalar a, endian_scalar b) {
    return a.get() == b.get();
  }
  NANOM_HD friend constexpr auto operator<=>(endian_scalar a, endian_scalar b) {
    return a.get() <=> b.get();
  }
  template <class U>
    requires(std::integral<U> || std::floating_point<U>)
  NANOM_HD friend constexpr bool operator==(endian_scalar a, U b) {
    return detail::wire_eq(a.get(), b);
  }
  template <class U>
    requires(std::integral<U> || std::floating_point<U>)
  NANOM_HD friend constexpr auto operator<=>(endian_scalar a, U b) {
    return detail::wire_cmp(a.get(), b);
  }
};
template <class T> using be = endian_scalar<T, std::endian::big>;
template <class T> using le = endian_scalar<T, std::endian::little>;

/// be_uint<Bytes> / le_uint<Bytes> — fixed-width byte-aligned unsigned wire
/// integers of any width 1..8 bytes (notably 24-bit be_u24_t and 48-bit
/// be_u48_t for gPTP timestamps, SOME/IP TTLs, and 24-bit frame lengths).
template <std::size_t Bytes, std::endian E>
  requires(Bytes >= 1 && Bytes <= 8)
struct endian_uint {
  using value_type = detail::uint_for_bytes<Bytes>;
  static constexpr std::endian order      = E;
  static constexpr std::size_t wire_bytes = Bytes;
  std::array<std::byte, Bytes> raw{};

  constexpr endian_uint() = default;
  constexpr endian_uint(value_type v) { set(v); }

  NANOM_HD constexpr value_type get() const {
    value_type u = 0;
    if constexpr (E == std::endian::big)
      for (std::size_t i = 0; i < Bytes; ++i) u = value_type((u << 8) | std::uint8_t(raw[i]));
    else
      for (std::size_t i = 0; i < Bytes; ++i)
        u = value_type(u | (value_type(std::uint8_t(raw[i])) << (8 * i)));
    return u;
  }
  NANOM_HD constexpr void set(value_type v) {
    if constexpr (E == std::endian::big)
      for (std::size_t i = 0; i < Bytes; ++i)
        raw[i] = std::byte((v >> (8 * (Bytes - 1 - i))) & 0xff);
    else
      for (std::size_t i = 0; i < Bytes; ++i) raw[i] = std::byte((v >> (8 * i)) & 0xff);
  }
  NANOM_HD constexpr operator value_type() const { return get(); }

  NANOM_HD friend constexpr bool operator==(endian_uint a, endian_uint b) {
    return a.raw == b.raw;
  }
  NANOM_HD friend constexpr auto operator<=>(endian_uint a, endian_uint b) {
    return a.get() <=> b.get();
  }
  template <class U>
    requires(std::integral<U>)
  NANOM_HD friend constexpr bool operator==(endian_uint a, U b) {
    return detail::wire_eq(a.get(), b);
  }
  template <class U>
    requires(std::integral<U>)
  NANOM_HD friend constexpr auto operator<=>(endian_uint a, U b) {
    return detail::wire_cmp(a.get(), b);
  }
};
template <std::size_t Bytes> using be_uint = endian_uint<Bytes, std::endian::big>;
template <std::size_t Bytes> using le_uint = endian_uint<Bytes, std::endian::little>;
using be_u24_t = be_uint<3>;
using le_u24_t = le_uint<3>;
using be_u48_t = be_uint<6>;
using le_u48_t = le_uint<6>;

namespace detail {
template <unsigned Bits>
using uint_for_bits = uint_for_bytes<(Bits + 7) / 8>;
}

/// ubits<N> / ibits<N> — an N-bit unsigned/signed field. Consecutive bit
/// fields in a described struct are packed together; each run must end on a
/// byte boundary (checked at compile time). Default bit order is msb0
/// (network); pass bit_order::lsb0 for LSB-first register layouts. Orders may
/// be mixed between runs, but no byte may hold bits of both orders (msb0 fills a
/// byte from the top, lsb0 from the bottom; a compile-time check enforces it).
template <unsigned N, bit_order O = bit_order::msb0>
  requires(N >= 1 && N <= 64)
struct ubits {
  using value_type = detail::uint_for_bits<N>;
  static constexpr unsigned  bits  = N;
  static constexpr bit_order order = O;
  value_type v{};

  constexpr ubits() = default;
  constexpr ubits(value_type x) : v(x) {}
  constexpr ubits& operator=(value_type x) { v = x; return *this; }
  constexpr operator value_type() const { return v; }

  friend constexpr bool operator==(ubits a, ubits b) = default;
  friend constexpr auto operator<=>(ubits a, ubits b) = default;
  template <class U>
    requires(std::integral<U>)
  friend constexpr bool operator==(ubits a, U b) { return detail::wire_eq(a.v, b); }
  template <class U>
    requires(std::integral<U>)
  friend constexpr auto operator<=>(ubits a, U b) { return detail::wire_cmp(a.v, b); }
};
template <unsigned N, bit_order O = bit_order::msb0>
  requires(N >= 2 && N <= 64)
struct ibits {
  using value_type = std::make_signed_t<detail::uint_for_bits<N>>;
  static constexpr unsigned  bits  = N;
  static constexpr bit_order order = O;
  value_type v{};

  constexpr ibits() = default;
  constexpr ibits(value_type x) : v(x) {}
  constexpr ibits& operator=(value_type x) { v = x; return *this; }
  constexpr operator value_type() const { return v; }

  friend constexpr bool operator==(ibits a, ibits b) = default;
  friend constexpr auto operator<=>(ibits a, ibits b) = default;
  template <class U>
    requires(std::integral<U>)
  friend constexpr bool operator==(ibits a, U b) { return detail::wire_eq(a.v, b); }
  template <class U>
    requires(std::integral<U>)
  friend constexpr auto operator<=>(ibits a, U b) { return detail::wire_cmp(a.v, b); }
};

// ---------------------------------------------------------------------------
// 17. struct registration — NANOM_DESCRIBE (C++26: this macro layer is the
//     only thing P2996 reflection will replace)
// ---------------------------------------------------------------------------

/// Specialized by NANOM_DESCRIBE. The single customization point for all
/// reflection: strct(), overlay(), schema_of(), soa, to_json, csv…
template <class T>
struct describe;  // intentionally undefined for unregistered types

template <class T>
concept Described = requires {
  describe<std::remove_cv_t<T>>::fields();
  describe<std::remove_cv_t<T>>::name();
};

namespace detail {
template <class M> struct member_type;
template <class C, class M> struct member_type<M C::*> { using type = M; };
template <auto P> using member_t = typename member_type<std::remove_cv_t<decltype(P)>>::type;

/// One registered field: name + member pointer, all compile-time.
template <fixed_string Name, auto MemPtr>
struct fld {
  static constexpr auto name    = Name;
  static constexpr auto mem_ptr = MemPtr;
  using value_type              = member_t<MemPtr>;
};

/// Visit every registered field of T in declaration order: v(f) receives a fld<> value — read
/// decltype(f)::name / ::mem_ptr / member_t<decltype(f)::mem_ptr>. THE one field-iteration
/// primitive: every walk over describe<T>::fields() in the library goes through here, so the
/// tuple-unpacking boilerplate lives in exactly one place.
template <class T, class V>
NANOM_HD constexpr void for_each_field(V&& v) {
  std::apply([&](auto... f) { (v(f), ...); }, describe<std::remove_cv_t<T>>::fields());
}
}  // namespace detail

// (The two describe<T> providers — nanom26.hpp reflection / describe_macro.hpp registration
// macro — are included at the END of this header, outside namespace nanom; see there.)

// ---------------------------------------------------------------------------
// 18. wire traits, user-defined wire_codec<T>, & compile-time layout
// ---------------------------------------------------------------------------

/// Public customization point for user-defined wire field types (fixed-point,
/// float16/bfloat16, scaled integers, validated enums, custom bit encodings).
///
/// Specialize `nanom::wire_codec<MyType>` with:
///   using wire_type = ...;  // any built-in wire type (be<u16>, le<i16>, ubits<12>, ...)
///   static constexpr MyType decode(WireDecoded raw);
/// Optional write-side hook (used by emit.hpp / craft.hpp / overlay_mut):
///   static constexpr auto encode(const MyType& v);  // returns WireDecoded or wire_type or expected<..., const char*>
/// Optional Arrow/SoA/JSON projection hook (used by schema.hpp / soa.hpp):
///   static constexpr auto to_arrow(const MyType& v); // returns an Arrow-native scalar (e.g. double, uint8_t)
template <class T>
struct wire_codec {};

template <class T>
concept CustomWireCodec = requires {
  typename wire_codec<std::remove_cvref_t<T>>::wire_type;
  &wire_codec<std::remove_cvref_t<T>>::decode;
};

namespace detail {

template <class F> struct wire;  // wire representation of one field type

template <class F>
  requires CustomWireCodec<F>
struct wire<F> {
  using raw_wire = typename wire_codec<std::remove_cvref_t<F>>::wire_type;
  static constexpr std::size_t bits = wire<raw_wire>::bits;
  static constexpr bool is_bits = wire<raw_wire>::is_bits;
  using decoded = std::remove_cvref_t<F>;
};

template <class T>
  requires((std::integral<T> || std::floating_point<T>) && !CustomWireCodec<T>)
struct wire<T> {                                 // native scalar: endianness
  static constexpr std::size_t bits = 8 * sizeof(T);   // chosen at parse time
  static constexpr bool is_bits = false;
  using decoded = T;
};
template <class T, std::endian E>
struct wire<endian_scalar<T, E>> {
  static constexpr std::size_t bits = 8 * sizeof(T);
  static constexpr bool is_bits = false;
  using decoded = T;
};
template <std::size_t Bytes, std::endian E>
struct wire<endian_uint<Bytes, E>> {
  static constexpr std::size_t bits = 8 * Bytes;
  static constexpr bool is_bits = false;
  using decoded = typename endian_uint<Bytes, E>::value_type;
};
template <unsigned N, bit_order O>
struct wire<ubits<N, O>> {
  static constexpr std::size_t bits = N;
  static constexpr bool is_bits = true;
  using decoded = typename ubits<N, O>::value_type;
};
template <unsigned N, bit_order O>
struct wire<ibits<N, O>> {
  static constexpr std::size_t bits = N;
  static constexpr bool is_bits = true;
  using decoded = typename ibits<N, O>::value_type;
};
template <class U, std::size_t N>
struct wire<std::array<U, N>> {
  static constexpr std::size_t bits = N * wire<U>::bits;
  static constexpr bool is_bits = false;
  using decoded = std::array<typename wire<U>::decoded, N>;
  static_assert(!wire<U>::is_bits, "arrays of bit fields are not supported");
};
template <Described T>
  requires(!CustomWireCodec<T>)
struct wire<T> {
  static constexpr std::size_t bits = []() {
    std::size_t total = 0;
    for_each_field<T>([&](auto f) { total += wire<member_t<decltype(f)::mem_ptr>>::bits; });
    return total;
  }();
  static constexpr bool is_bits = false;
  using decoded = T;
};

template <class T>
constexpr std::size_t field_count_v = std::tuple_size_v<decltype(describe<T>::fields())>;

/// Bit offset of every field, computed once at compile time.
template <Described T>
NANOM_HD constexpr auto field_bit_offsets() {
  std::array<std::size_t, field_count_v<T>> off{};
  std::size_t cur = 0, i = 0;
  for_each_field<T>([&](auto f) {
    off[i++] = cur;
    cur += wire<member_t<decltype(f)::mem_ptr>>::bits;
  });
  return off;
}

template <class F> struct bit_order_of { static constexpr int value = -1; };  // not a bit field
template <unsigned N, bit_order O> struct bit_order_of<ubits<N, O>> { static constexpr int value = int(O); };
template <unsigned N, bit_order O> struct bit_order_of<ibits<N, O>> { static constexpr int value = int(O); };
template <CustomWireCodec F>
struct bit_order_of<F> {
  static constexpr int value = bit_order_of<typename wire_codec<std::remove_cvref_t<F>>::wire_type>::value;
};

/// Layout validity: every non-bit field byte-aligned, total a whole number of
/// bytes, and no byte shared by msb0 and lsb0 bit fields (the two orders fill a
/// byte from opposite ends, so a shared byte has no single meaning: each order
/// run must start and end on a byte boundary). Evaluated at compile time;
/// strct/overlay/emit static_assert on it.
template <Described T>
constexpr bool layout_ok() {
  constexpr auto off = field_bit_offsets<T>();
  bool ok = wire<T>::bits % 8 == 0;
  std::size_t i = 0;
  int prev_order = -1;          // order of the bit field before, or -1
  std::size_t prev_end = 0;     // its end bit
  for_each_field<T>([&](auto f) {
    using F = member_t<decltype(f)::mem_ptr>;
    ok = ok && (wire<F>::is_bits || off[i] % 8 == 0);
    constexpr int o = bit_order_of<F>::value;
    if (o >= 0 && prev_order >= 0 && o != prev_order) ok = ok && prev_end % 8 == 0;
    prev_order = o;
    prev_end = off[i] + wire<F>::bits;
    ++i;
  });
  return ok;
}

}  // namespace detail

/// Serialized size of a described struct on the wire, in bytes.
template <Described T>
inline constexpr std::size_t wire_size_v = detail::wire<T>::bits / 8;

namespace detail {

template <class T> struct is_std_array : std::false_type {};
template <class U, std::size_t N> struct is_std_array<std::array<U, N>> : std::true_type {};
template <class T> constexpr bool is_std_array_v = is_std_array<T>::value;

/// A std::array of a plain 1-byte integral (MAC / IP address, name field): its
/// wire bytes ARE the value, so an overlay can hand back a zero-copy span.
template <class T> struct is_byte_array : std::false_type {};
template <class E, std::size_t N>
struct is_byte_array<std::array<E, N>>
    : std::bool_constant<std::is_integral_v<E> && sizeof(E) == 1> {};
template <class T> constexpr bool is_byte_array_v = is_byte_array<T>::value;

template <class F>
NANOM_HD constexpr F assign_field(const std::byte* p, std::size_t bitoff, std::endian dflt);

template <class F, std::size_t BitOff>
NANOM_HD NANOM_ALWAYS_INLINE constexpr typename wire<F>::decoded decode_field_at(const std::byte* p,
                                                                                 std::endian dflt);
template <class F, std::size_t BitOff>
NANOM_HD NANOM_ALWAYS_INLINE constexpr F assign_field_at(const std::byte* p, std::endian dflt);
template <Described T, std::size_t BaseBitOff = 0>
NANOM_HD NANOM_ALWAYS_INLINE constexpr T decode_struct_at(const std::byte* p, std::endian dflt);

template <Described T, class Fn, std::size_t... I>
NANOM_HD NANOM_ALWAYS_INLINE constexpr void for_each_field_offset_impl(Fn&& fn,
                                                                       std::index_sequence<I...>) {
  constexpr auto fs = describe<std::remove_cvref_t<T>>::fields();
  constexpr auto offs = field_bit_offsets<std::remove_cvref_t<T>>();
  (fn(std::get<I>(fs), std::integral_constant<std::size_t, offs[I]>{}), ...);
}

/// Visit every field of T with its compile-time bit offset as std::integral_constant<std::size_t, Off>.
template <Described T, class Fn>
NANOM_HD NANOM_ALWAYS_INLINE constexpr void for_each_field_with_offset(Fn&& fn) {
  for_each_field_offset_impl<T>(std::forward<Fn>(fn),
                                std::make_index_sequence<field_count_v<std::remove_cvref_t<T>>>{});
}

template <class U>
NANOM_HD NANOM_ALWAYS_INLINE constexpr U load_uint_bytes(const std::byte* q, std::endian order) {
  if consteval {
    U u = 0;
    if (order == std::endian::big)
      for (std::size_t i = 0; i < sizeof(U); ++i) u = U(U(u << 8) | std::uint8_t(q[i]));
    else
      for (std::size_t i = 0; i < sizeof(U); ++i) u |= U(U(std::uint8_t(q[i])) << (8 * i));
    return u;
  } else {
    U u{};
    std::memcpy(&u, q, sizeof(U));
    if constexpr (sizeof(U) > 1) {
      if (order != std::endian::native) u = std::byteswap(u);
    }
    return u;
  }
}

/// Decode one field value at compile-time bit offset BitOff.
template <class F, std::size_t BitOff>
NANOM_HD NANOM_ALWAYS_INLINE constexpr typename wire<F>::decoded decode_field_at(const std::byte* p,
                                                                                 std::endian dflt) {
  using D = typename wire<F>::decoded;
  if constexpr (CustomWireCodec<F>) {
    using W = typename wire_codec<std::remove_cvref_t<F>>::wire_type;
    return wire_codec<std::remove_cvref_t<F>>::decode(decode_field_at<W, BitOff>(p, dflt));
  } else if constexpr (std::integral<F> || std::floating_point<F>) {
    using U = uint_for_bytes<sizeof(F)>;
    return std::bit_cast<F>(load_uint_bytes<U>(p + BitOff / 8, dflt));
  } else if constexpr (requires { F::order; F::bits; }) {  // ubits / ibits
    using VT = typename F::value_type;
    constexpr unsigned N = F::bits;
    std::uint64_t raw;
    if constexpr (F::order == bit_order::msb0 && ((BitOff % 8) + N) <= 64u) {
      constexpr unsigned startbit = unsigned(BitOff % 8);
      constexpr unsigned nbytes = (startbit + N + 7) / 8;
      constexpr unsigned shift = nbytes * 8 - startbit - N;
      const std::byte* q = p + BitOff / 8;
      std::uint64_t w = 0;
      for (unsigned i = 0; i < nbytes; ++i) w = (w << 8) | std::uint8_t(q[i]);
      raw = (w >> shift) & (~std::uint64_t(0) >> (64 - N));
    } else if constexpr (F::order == bit_order::lsb0 && ((BitOff % 8) + N) <= 64u) {
      constexpr unsigned startbit = unsigned(BitOff % 8);
      constexpr unsigned nbytes = (startbit + N + 7) / 8;
      const std::byte* q = p + BitOff / 8;
      std::uint64_t w = 0;
      for (unsigned i = 0; i < nbytes; ++i) w |= std::uint64_t(std::uint8_t(q[i])) << (8 * i);
      raw = (w >> startbit) & (~std::uint64_t(0) >> (64 - N));
    } else {
      input fake{p + BitOff / 8, p + (BitOff + N + 7) / 8, p};
      raw = read_bits(bit_input{fake, BitOff % 8}, N, F::order)->value;
    }
    if constexpr (std::is_signed_v<VT>) {
      using UV = std::make_unsigned_t<VT>;
      UV u = UV(raw);
      const UV sign = UV(1) << (N - 1);
      if (u & sign) u |= ~((sign << 1) - 1);          // sign-extend
      return std::bit_cast<VT>(u);
    } else {
      return VT(raw);
    }
  } else if constexpr (requires { F::wire_bytes; F::order; typename F::value_type; }) {  // be_uint / le_uint
    using U = typename F::value_type;
    constexpr std::size_t B = F::wire_bytes;
    if constexpr (B == sizeof(U)) {
      return load_uint_bytes<U>(p + BitOff / 8, F::order);
    } else {
      const std::byte* q = p + BitOff / 8;
      U u = 0;
      if constexpr (F::order == std::endian::big)
        for (std::size_t i = 0; i < B; ++i) u = U((u << 8) | std::uint8_t(q[i]));
      else
        for (std::size_t i = 0; i < B; ++i) u = U(u | (U(std::uint8_t(q[i])) << (8 * i)));
      return u;
    }
  } else if constexpr (requires { F::order; typename F::value_type; }) {  // be/le
    using T = typename F::value_type;
    using U = uint_for_bytes<sizeof(T)>;
    return std::bit_cast<T>(load_uint_bytes<U>(p + BitOff / 8, F::order));
  } else if constexpr (is_byte_array_v<F>) {
    D out{};
    if consteval {
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<typename D::value_type>(p[BitOff / 8 + i]);
    } else {
      std::memcpy(out.data(), p + BitOff / 8, out.size());
    }
    return out;
  } else if constexpr (is_std_array_v<F>) {
    using E = typename F::value_type;
    D out{};
    constexpr std::size_t eb = wire<E>::bits;
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = decode_field<E>(p, BitOff + i * eb, dflt);
    return out;
  } else {  // nested described struct
    return decode_struct_at<F, BitOff>(p, dflt);
  }
}

/// Decode one field value from wire bytes. `p` points at the struct start;
/// bitoff is the field's bit offset from p. Used by both strct() and view<T>.
template <class F>
NANOM_HD constexpr typename wire<F>::decoded decode_field(const std::byte* p, std::size_t bitoff,
                                                 std::endian dflt) {
  using D = typename wire<F>::decoded;
  if constexpr (CustomWireCodec<F>) {
    using W = typename wire_codec<std::remove_cvref_t<F>>::wire_type;
    return wire_codec<std::remove_cvref_t<F>>::decode(decode_field<W>(p, bitoff, dflt));
  } else if constexpr (std::integral<F> || std::floating_point<F>) {
    using U = uint_for_bytes<sizeof(F)>;
    return std::bit_cast<F>(load_uint_bytes<U>(p + bitoff / 8, dflt));
  } else if constexpr (requires { F::order; F::bits; }) {  // ubits / ibits
    using VT = typename F::value_type;
    constexpr unsigned N = F::bits;
    std::uint64_t raw;
    if constexpr (F::order == bit_order::msb0 && (7u + N) <= 64u) {
      // fast path: load the covering bytes as one big-endian word and
      // shift+mask — O(bytes) instead of read_bits' O(bits) loop.
      const std::byte* q = p + bitoff / 8;
      const unsigned startbit = unsigned(bitoff % 8);
      const unsigned nbytes = (startbit + N + 7) / 8;
      std::uint64_t w = 0;
      for (unsigned i = 0; i < nbytes; ++i) w = (w << 8) | std::uint8_t(q[i]);
      const unsigned shift = nbytes * 8 - startbit - N;
      raw = (w >> shift) & (~std::uint64_t(0) >> (64 - N));
    } else if constexpr (F::order == bit_order::lsb0 && (7u + N) <= 64u) {
      // symmetric O(bytes) fast path for little-endian bit fields
      const std::byte* q = p + bitoff / 8;
      const unsigned startbit = unsigned(bitoff % 8);
      const unsigned nbytes = (startbit + N + 7) / 8;
      std::uint64_t w = 0;
      for (unsigned i = 0; i < nbytes; ++i) w |= std::uint64_t(std::uint8_t(q[i])) << (8 * i);
      raw = (w >> startbit) & (~std::uint64_t(0) >> (64 - N));
    } else {
      input fake{p + bitoff / 8, p + (bitoff + N + 7) / 8, p};
      raw = read_bits(bit_input{fake, bitoff % 8}, N, F::order)->value;
    }
    if constexpr (std::is_signed_v<VT>) {
      using UV = std::make_unsigned_t<VT>;
      UV u = UV(raw);
      const UV sign = UV(1) << (N - 1);
      if (u & sign) u |= ~((sign << 1) - 1);          // sign-extend
      return std::bit_cast<VT>(u);
    } else {
      return VT(raw);
    }
  } else if constexpr (requires { F::wire_bytes; F::order; typename F::value_type; }) {  // be_uint / le_uint
    using U = typename F::value_type;
    constexpr std::size_t B = F::wire_bytes;
    if constexpr (B == sizeof(U)) {
      return load_uint_bytes<U>(p + bitoff / 8, F::order);
    } else {
      const std::byte* q = p + bitoff / 8;
      U u = 0;
      if constexpr (F::order == std::endian::big)
        for (std::size_t i = 0; i < B; ++i) u = U((u << 8) | std::uint8_t(q[i]));
      else
        for (std::size_t i = 0; i < B; ++i) u = U(u | (U(std::uint8_t(q[i])) << (8 * i)));
      return u;
    }
  } else if constexpr (requires { F::order; typename F::value_type; }) {  // be/le
    using T = typename F::value_type;
    using U = uint_for_bytes<sizeof(T)>;
    return std::bit_cast<T>(load_uint_bytes<U>(p + bitoff / 8, F::order));
  } else if constexpr (is_byte_array_v<F>) {
    D out{};
    if consteval {
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<typename D::value_type>(p[bitoff / 8 + i]);
    } else {
      std::memcpy(out.data(), p + bitoff / 8, out.size());
    }
    return out;
  } else if constexpr (is_std_array_v<F>) {
    using E = typename F::value_type;
    D out{};
    constexpr std::size_t eb = wire<E>::bits;
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = decode_field<E>(p, bitoff + i * eb, dflt);
    return out;
  } else {  // nested described struct
    return decode_struct_at<F, 0>(p + bitoff / 8, dflt);
  }
}

/// Like decode_field_at, but produces the FIELD type (so be<u16> members keep
/// their raw wire bytes instead of being converted to host order).
template <class F, std::size_t BitOff>
NANOM_HD NANOM_ALWAYS_INLINE constexpr F assign_field_at(const std::byte* p, std::endian dflt) {
  if constexpr (CustomWireCodec<F>) {
    return decode_field_at<F, BitOff>(p, dflt);
  } else if constexpr (requires(F f) { f.raw; typename F::value_type; }) {  // be/le: copy raw
    F out;
    if consteval {
      for (std::size_t i = 0; i < out.raw.size(); ++i) out.raw[i] = p[BitOff / 8 + i];
    } else {
      std::memcpy(out.raw.data(), p + BitOff / 8, out.raw.size());
    }
    return out;
  } else if constexpr (requires { F::order; F::bits; }) {  // ubits/ibits
    return F{decode_field_at<F, BitOff>(p, dflt)};
  } else if constexpr (is_byte_array_v<F>) {
    F out{};
    if consteval {
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<typename F::value_type>(p[BitOff / 8 + i]);
    } else {
      std::memcpy(out.data(), p + BitOff / 8, out.size());
    }
    return out;
  } else if constexpr (is_std_array_v<F>) {
    using E = typename F::value_type;
    F out{};
    constexpr std::size_t eb = wire<E>::bits;
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = assign_field<E>(p, BitOff + i * eb, dflt);
    return out;
  } else if constexpr (std::integral<F> || std::floating_point<F>) {
    return decode_field_at<F, BitOff>(p, dflt);
  } else {  // nested described struct
    return decode_struct_at<F, BitOff>(p, dflt);
  }
}

/// Like decode_field, but produces the FIELD type (runtime bitoff overload for arrays).
template <class F>
NANOM_HD constexpr F assign_field(const std::byte* p, std::size_t bitoff, std::endian dflt) {
  if constexpr (CustomWireCodec<F>) {
    return decode_field<F>(p, bitoff, dflt);
  } else if constexpr (requires(F f) { f.raw; typename F::value_type; }) {  // be/le: copy raw
    F out;
    if consteval {
      for (std::size_t i = 0; i < out.raw.size(); ++i) out.raw[i] = p[bitoff / 8 + i];
    } else {
      std::memcpy(out.raw.data(), p + bitoff / 8, out.raw.size());
    }
    return out;
  } else if constexpr (requires { F::order; F::bits; }) {  // ubits/ibits
    return F{decode_field<F>(p, bitoff, dflt)};
  } else if constexpr (is_byte_array_v<F>) {
    F out{};
    if consteval {
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<typename F::value_type>(p[bitoff / 8 + i]);
    } else {
      std::memcpy(out.data(), p + bitoff / 8, out.size());
    }
    return out;
  } else if constexpr (is_std_array_v<F>) {
    using E = typename F::value_type;
    F out{};
    constexpr std::size_t eb = wire<E>::bits;
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = assign_field<E>(p, bitoff + i * eb, dflt);
    return out;
  } else if constexpr (std::integral<F> || std::floating_point<F>) {
    return decode_field<F>(p, bitoff, dflt);
  } else {  // nested described struct
    return decode_struct_at<F, 0>(p + bitoff / 8, dflt);
  }
}

template <Described T, std::size_t BaseBitOff, std::size_t... I>
NANOM_HD NANOM_ALWAYS_INLINE constexpr T decode_struct_impl(const std::byte* p, std::endian dflt,
                                                            std::index_sequence<I...>) {
  T out{};
  constexpr auto fs = describe<T>::fields();
  constexpr auto offs = field_bit_offsets<T>();
  ((out.*(std::tuple_element_t<I, decltype(fs)>::mem_ptr) =
        assign_field_at<member_t<std::tuple_element_t<I, decltype(fs)>::mem_ptr>,
                        BaseBitOff + offs[I]>(p, dflt)),
   ...);
  return out;
}

template <Described T, std::size_t BaseBitOff>
NANOM_HD NANOM_ALWAYS_INLINE constexpr T decode_struct_at(const std::byte* p, std::endian dflt) {
  return decode_struct_impl<T, BaseBitOff>(p, dflt, std::make_index_sequence<field_count_v<T>>{});
}

template <Described T, fixed_string Name>
NANOM_HD constexpr std::size_t field_index() {
  std::size_t idx = std::size_t(-1), i = 0;
  for_each_field<T>([&](auto f) {
    if (decltype(f)::name == Name.sv()) idx = i;
    ++i;
  });
  return idx;
}
template <Described T, std::size_t I>
using field_type_at = member_t<std::remove_cvref_t<decltype(std::get<I>(describe<T>::fields()))>::mem_ptr>;

}  // namespace detail

// ---------------------------------------------------------------------------
// 18b. public reflection & wire-layout queries (for downstream libraries)
// ---------------------------------------------------------------------------

/// One registered field descriptor: `name`, `mem_ptr`, and `value_type`.
template <fixed_string Name, auto MemPtr>
using field_desc = detail::fld<Name, MemPtr>;

/// Member value type for a pointer-to-member `MemPtr`.
template <auto MemPtr>
using member_t = detail::member_t<MemPtr>;

/// Number of registered fields in a Described struct.
template <Described T>
inline constexpr std::size_t field_count_v = detail::field_count_v<std::remove_cv_t<T>>;

/// Visit every registered field of T in declaration order: `fn(field<Name, MemPtr>{})`.
template <Described T, class Fn>
NANOM_HD constexpr void for_each_field(Fn&& fn) {
  detail::for_each_field<std::remove_cv_t<T>>(std::forward<Fn>(fn));
}

/// Visit every registered field of T with its compile-time bit offset as `std::integral_constant`.
template <Described T, class Fn>
NANOM_HD constexpr void for_each_field_with_offset(Fn&& fn) {
  detail::for_each_field_with_offset<std::remove_cv_t<T>>(std::forward<Fn>(fn));
}

/// Index of field `Name` in T, or `std::size_t(-1)` if absent.
template <Described T, fixed_string Name>
NANOM_HD constexpr std::size_t field_index() {
  return detail::field_index<std::remove_cv_t<T>, Name>();
}

template <Described T, fixed_string Name>
inline constexpr std::size_t field_index_v = field_index<T, Name>();

/// Member type of field `I` in T.
template <Described T, std::size_t I>
using field_type_t = detail::field_type_at<std::remove_cv_t<T>, I>;

/// Compile-time bit offsets (msb0 from struct start) of every field in T.
template <Described T>
NANOM_HD constexpr auto field_bit_offsets() {
  return detail::field_bit_offsets<std::remove_cv_t<T>>();
}

/// Compile-time bit offset of field `Name` in T (fails with static_assert if absent).
template <Described T, fixed_string Name>
inline constexpr std::size_t field_bit_offset_v = [] {
  constexpr std::size_t i = field_index<T, Name>();
  static_assert(i != std::size_t(-1), "nanom: unknown field name");
  return field_bit_offsets<T>()[i];
}();

/// Width in bits of a wire field type F (scalar, be/le, ubits/ibits, array, or Described struct).
template <class F>
inline constexpr std::size_t wire_bits_v = detail::wire<F>::bits;

/// Host-order decoded value type of a wire field type F.
template <class F>
using decoded_t = typename detail::wire<F>::decoded;

/// Type traits for fixed-size arrays in wire structs.
template <class T>
inline constexpr bool is_std_array_v = detail::is_std_array_v<T>;
template <class T>
inline constexpr bool is_byte_array_v = detail::is_byte_array_v<T>;

// ---------------------------------------------------------------------------
// 19. strct<T>() — parse a registered struct by value; the workhorse
// ---------------------------------------------------------------------------

/// strct<T>() — a parser producing T. Walks the registered fields in order:
/// be<>/le<> fields keep wire bytes, plain scalars use `dflt` endianness
/// (default: host), bit fields consume bits, arrays and nested described
/// structs recurse. Fixed wire size (wire_size_v<T>), so it composes freely:
/// many0(strct<eth_hdr>()), length_value(be_u16, strct<tlv>()), …
template <Described T>
constexpr auto strct(std::endian dflt = std::endian::native) {
  static_assert(detail::layout_ok<T>(),
                "nanom: bit fields must pack to byte boundaries, every non-bit "
                "field must start byte-aligned, and msb0 / lsb0 runs must not share a byte");
  return [dflt](input in) -> result<T> {
    constexpr std::size_t need = wire_size_v<T>;
    if (in.size() < need) return make_incomplete(in, need - in.size());
    return done{detail::decode_struct_at<T, 0>(in.first, dflt), in.advance(need)};
  };
}

/// footer<T>() — parse a registered struct from the END of the input (file trailers: Lance's
/// 40-byte footer, a Parquet/ORC length+magic tail, ZIP's end-of-central-directory). The value is
/// decoded exactly as strct<T>() would; `rest` is everything BEFORE the footer (the body), so the
/// next step can address metadata by offsets taken from the footer.
template <Described T>
constexpr auto footer(std::endian dflt = std::endian::native) {
  return [dflt](input in) -> result<T> {
    constexpr std::size_t need = wire_size_v<T>;
    if (in.size() < need) return make_incomplete(in, need - in.size());
    auto r = strct<T>(dflt)(in.advance(in.size() - need));
    if (!r) return unexp(r.error());
    return done{std::move(r->value), in.with_range(in.first, in.last - need)};
  };
}

// ---------------------------------------------------------------------------
// 20. view<T> / overlay<T>() — zero-copy lazy access: get<"field">()
// ---------------------------------------------------------------------------

namespace detail {
NANOM_HD inline constexpr void guard_view_pointer(const std::byte* p) {
  if consteval {
    (void)p;
    return;
  }
#if NANOM_GUARD_VIEWS
  assert(p != nullptr && "nanom: view access on null/uninitialized overlay");
#else
  (void)p;
#endif
}
}  // namespace detail

/// Zero-copy lifetime contracts (enforced by documentation + debug guards; see
/// docs/MEMORY_SAFETY.md). constexpr flags let tests assert the API surface.
inline constexpr bool overlay_wire_must_be_immutable = true;
inline constexpr bool span_lifetime_is_caller_scoped   = true;
/// Set true when span/view lifetime is runtime-enforced (e.g. via wire_arena on all parses).
inline constexpr bool runtime_span_lifetime_is_enforced = false;
/// Set true when in-place wire mutation behind a live view is runtime-detected.
inline constexpr bool wire_mutation_is_runtime_detected = false;

namespace detail {
template <fixed_string Bad, fixed_string... Valid>
struct field_not_found {
  static constexpr bool value = false;
};
template <fixed_string Bad, class... Flds>
consteval void diagnose_unknown_field(std::tuple<Flds...>) {
  static_assert(field_not_found<Bad, Flds::name...>::value,
                "nanom: unknown field name (see field_not_found template arguments for valid fields)");
}
}  // namespace detail

/// A zero-copy overlay of T's wire format over the original buffer. Fields
/// decode on access (endian conversion / bit extraction), nothing is stored.
template <Described T>
struct view {
  const std::byte* p    = nullptr;
  std::endian      dflt = std::endian::native;  ///< order for plain scalars
#if NANOM_GENERATION
  const wire_arena* arena = nullptr;
  std::uint64_t     gen   = 0;
#endif

  NANOM_HD constexpr bool valid() const noexcept { return p != nullptr; }

  /// Decoded value of the named field. Unknown names are a compile error listing valid fields.
  template <fixed_string Name>
  NANOM_HD constexpr auto get() const {
    detail::guard_view_pointer(p);
#if NANOM_GENERATION
    if consteval {
    } else {
      detail::check_wire_access(arena, gen, p, wire_size_v<T>, "view::get");
    }
#endif
    constexpr std::size_t I = detail::field_index<T, Name>();
    if constexpr (I == std::size_t(-1)) {
      detail::diagnose_unknown_field<Name>(describe<T>::fields());
    } else {
      using F = detail::field_type_at<T, I>;
      constexpr std::size_t off = detail::field_bit_offsets<T>()[I];
      if constexpr (Described<F> && !CustomWireCodec<F>) {
#if NANOM_GENERATION
        return view<F>{p + off / 8, dflt, arena, gen};
#else
        return view<F>{p + off / 8, dflt};
#endif
      } else if constexpr (detail::is_byte_array_v<F>) {
        // byte array (MAC / IPv4 / IPv6 address, name field…): the wire bytes ARE
        // the value, so return a zero-copy span into the buffer instead of
        // materializing a std::array. get<"src">()[0] is then a single byte load.
#if NANOM_GENERATION
        return bytes(reinterpret_cast<const std::byte*>(p + off / 8), std::tuple_size_v<F>, arena,
                     gen);
#else
        return std::span<const typename F::value_type, std::tuple_size_v<F>>(
            reinterpret_cast<const typename F::value_type*>(p + off / 8), std::tuple_size_v<F>);
#endif
      } else {
        return detail::decode_field_at<F, off>(p, dflt);
      }
    }
  }
  /// The struct's raw wire bytes.
  NANOM_HD constexpr bytes raw() const {
    detail::guard_view_pointer(p);
#if NANOM_GENERATION
    if consteval {
    } else {
      detail::check_wire_access(arena, gen, p, wire_size_v<T>, "view::raw");
    }
#endif
#if NANOM_GENERATION
    return bytes{p, wire_size_v<T>, arena, gen};
#else
    return {p, wire_size_v<T>};
#endif
  }
  /// Materialize a full T (same as strct would produce).
  NANOM_HD constexpr T to_struct() const {
    detail::guard_view_pointer(p);
#if NANOM_GENERATION
    if consteval {
    } else {
      detail::check_wire_access(arena, gen, p, wire_size_v<T>, "view::to_struct");
    }
#endif
    return detail::decode_struct_at<T, 0>(p, dflt);
  }
};

/// overlay<T>() — parser yielding a view<T> (bounds-checked, zero-copy).
template <Described T>
constexpr auto overlay(std::endian dflt = std::endian::native) {
  static_assert(detail::layout_ok<T>(),
                "nanom: bit fields must pack to byte boundaries, every non-bit "
                "field must start byte-aligned, and msb0 / lsb0 runs must not share a byte");
  return [dflt](input in) -> result<view<T>> {
    constexpr std::size_t need = wire_size_v<T>;
    if (in.size() < need) return make_incomplete(in, need - in.size());
#if NANOM_GENERATION
    return done{view<T>{in.first, dflt, in.arena, in.gen}, in.advance(need)};
#else
    return done{view<T>{in.first, dflt}, in.advance(need)};
#endif
  };
}
}  // namespace nanom

// --- the two describe<T> providers ------------------------------------------------------------
// The seam above (describe<T> -> tuple of detail::fld<Name, MemPtr>) is synthesized either by C++26
// reflection or by the preprocessor macro. Both are included here, at global scope, once the seam is
// fully defined:
//   * nanom26.hpp — P2996 reflection auto-describes every eligible struct, macro-free (primary);
//   * describe_macro.hpp — NANOM_DESCRIBE (C++23); under reflection it degrades to a coverage
//     static_assert. Define NANOM_DESCRIBE_FORCE_MACRO to force explicit registration.
#if NANOM_HAS_REFLECTION
#include "nanom26.hpp"
#endif
#include "describe_macro.hpp"

#endif  // NANOM_REFLECT_HPP_INCLUDED
