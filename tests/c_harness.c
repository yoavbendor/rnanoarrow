// Licensed under the Apache License, Version 2.0.
// Apache C nanoarrow + nanoarrow_ipc oracle harness for testing rnanoarrow:
//   1. C nanoarrow builds a multi-type RecordBatch (u64, u32, u16, u8, i32, f64, bool, utf8, nullable, dictionary)
//   2. C nanoarrow validates and inspects any (ArrowArray, ArrowSchema) exported by rnanoarrow
//   3. C nanoarrow_ipc decodes IPC bytes written by rnanoarrow into an ArrowArrayStream
//   4. C nanoarrow_ipc encodes any ArrowArrayStream into IPC bytes for rnanoarrow to decode

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nanoarrow/nanoarrow.h"
#include "nanoarrow/nanoarrow_ipc.h"

// Build a reference 4-row RecordBatch directly in Apache C nanoarrow:
//   col 0: t_ns       (uint64, non-null): [100, 250, 500, 1000]
//   col 1: code       (uint16, non-null): [7, 42, 7, 999]
//   col 2: kind       (uint8,  non-null): [0, 1, 2, 3]
//   col 3: val        (double, nullable): [1.25, NULL, -3.5, 0.0]
//   col 4: flag       (bool,   non-null): [true, false, true, true]
//   col 5: label      (utf8,   nullable): ["alpha", "beta", NULL, "delta_long"]
//   col 6: cat        (dict<uint16, utf8>): indices [0, 1, 0, 2] -> ["Sync", "Follow_Up", "Pdelay_Req"]
#define NANOARROW_RETURN_NOT_OK_DBG(x) do { int _r = (x); if (_r != NANOARROW_OK) return __LINE__; } while (0)
int cna_make_sample_batch(struct ArrowArray* out_array, struct ArrowSchema* out_schema) {
  ArrowSchemaInit(out_schema);
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetTypeStruct(out_schema, 7));

  // Schema metadata
  struct ArrowBuffer meta_buf;
  NANOARROW_RETURN_NOT_OK_DBG(ArrowMetadataBuilderInit(&meta_buf, NULL));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowMetadataBuilderAppend(
      &meta_buf, ArrowCharView("producer"), ArrowCharView("c-nanoarrow")));
  int rc = ArrowSchemaSetMetadata(out_schema, (const char*)meta_buf.data);
  ArrowBufferReset(&meta_buf);
  if (rc != NANOARROW_OK) return rc;

  // Field 0: t_ns (uint64, non-null)
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetType(out_schema->children[0], NANOARROW_TYPE_UINT64));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetName(out_schema->children[0], "t_ns"));
  out_schema->children[0]->flags = 0;

  // Field 1: code (uint16, non-null)
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetType(out_schema->children[1], NANOARROW_TYPE_UINT16));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetName(out_schema->children[1], "code"));
  out_schema->children[1]->flags = 0;

  // Field 2: kind (uint8, non-null)
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetType(out_schema->children[2], NANOARROW_TYPE_UINT8));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetName(out_schema->children[2], "kind"));
  out_schema->children[2]->flags = 0;

  // Field 3: val (double, nullable)
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetType(out_schema->children[3], NANOARROW_TYPE_DOUBLE));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetName(out_schema->children[3], "val"));
  out_schema->children[3]->flags = ARROW_FLAG_NULLABLE;

  // Field 4: flag (bool, non-null)
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetType(out_schema->children[4], NANOARROW_TYPE_BOOL));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetName(out_schema->children[4], "flag"));
  out_schema->children[4]->flags = 0;

  // Field 5: label (utf8, nullable)
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetType(out_schema->children[5], NANOARROW_TYPE_STRING));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetName(out_schema->children[5], "label"));
  out_schema->children[5]->flags = ARROW_FLAG_NULLABLE;

  // Field 6: cat (dictionary<uint16, utf8>)
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetType(out_schema->children[6], NANOARROW_TYPE_UINT16));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaSetName(out_schema->children[6], "cat"));
  out_schema->children[6]->flags = 0;
  NANOARROW_RETURN_NOT_OK_DBG(ArrowSchemaAllocateDictionary(out_schema->children[6]));
  ArrowSchemaInit(out_schema->children[6]->dictionary);
  NANOARROW_RETURN_NOT_OK_DBG(
      ArrowSchemaSetType(out_schema->children[6]->dictionary, NANOARROW_TYPE_STRING));

  // Build arrays (ArrowArrayStartAppending recurses into children and dictionary)
  { struct ArrowError e; int r = ArrowArrayInitFromSchema(out_array, out_schema, &e); if (r) { fprintf(stderr, "INIT: %s root=%d\n", e.message, out_schema->release==NULL); for (int i=0;i<7;i++) fprintf(stderr,"c%d rel=%d dict=%p\n", i, out_schema->children[i]->release==NULL, (void*)out_schema->children[i]->dictionary); if (out_schema->children[6]->dictionary) fprintf(stderr,"dictrel=%d\n", out_schema->children[6]->dictionary->release==NULL); return __LINE__; } }
  NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayStartAppending(out_array));

  // Populate dictionary values: ["Sync", "Follow_Up", "Pdelay_Req"]
  NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendString(out_array->children[6]->dictionary, ArrowCharView("Sync")));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendString(out_array->children[6]->dictionary, ArrowCharView("Follow_Up")));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendString(out_array->children[6]->dictionary, ArrowCharView("Pdelay_Req")));
  NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayFinishBuildingDefault(out_array->children[6]->dictionary, NULL));

  const uint64_t ts_vals[4] = {100, 250, 500, 1000};
  const uint16_t code_vals[4] = {7, 42, 7, 999};
  const uint8_t kind_vals[4] = {0, 1, 2, 3};
  const uint8_t flag_vals[4] = {1, 0, 1, 1};
  const uint16_t cat_idx[4] = {0, 1, 0, 2};

  for (int i = 0; i < 4; i++) {
    NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendUInt(out_array->children[0], ts_vals[i]));
    NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendUInt(out_array->children[1], code_vals[i]));
    NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendUInt(out_array->children[2], kind_vals[i]));
    if (i == 1) {
      NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendNull(out_array->children[3], 1));
    } else {
      double dv = (i == 0) ? 1.25 : (i == 2 ? -3.5 : 0.0);
      NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendDouble(out_array->children[3], dv));
    }
    NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendInt(out_array->children[4], flag_vals[i]));
    if (i == 2) {
      NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendNull(out_array->children[5], 1));
    } else {
      const char* sv = (i == 0) ? "alpha" : (i == 1 ? "beta" : "delta_long");
      NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendString(out_array->children[5], ArrowCharView(sv)));
    }
    NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayAppendUInt(out_array->children[6], cat_idx[i]));
    NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayFinishElement(out_array));
  }

  NANOARROW_RETURN_NOT_OK_DBG(ArrowArrayFinishBuildingDefault(out_array, NULL));
  return NANOARROW_OK;
}

// Validate any (ArrowArray, ArrowSchema) using C nanoarrow's FULL validation level
// AND verify all values match our 4-row reference sample batch!
int cna_validate_and_check_sample_batch(const struct ArrowArray* array,
                                        const struct ArrowSchema* schema) {
  struct ArrowError err;
  ArrowErrorInit(&err);
  struct ArrowArrayView view;
  NANOARROW_RETURN_NOT_OK(ArrowArrayViewInitFromSchema(&view, schema, &err));
  int rc = ArrowArrayViewSetArray(&view, array, &err);
  if (rc == NANOARROW_OK) {
    rc = ArrowArrayViewValidate(&view, NANOARROW_VALIDATION_LEVEL_FULL, &err);
  }
  if (rc != NANOARROW_OK) {
    ArrowArrayViewReset(&view);
    return rc;
  }

  // Check values through C nanoarrow's ArrowArrayView accessors
  if (view.length != 4 || view.n_children != 7) {
    ArrowArrayViewReset(&view);
    return EINVAL;
  }
  const uint64_t exp_ts[4] = {100, 250, 500, 1000};
  const uint16_t exp_code[4] = {7, 42, 7, 999};
  const uint8_t exp_kind[4] = {0, 1, 2, 3};
  const int64_t exp_flag[4] = {1, 0, 1, 1};
  const uint16_t exp_cat[4] = {0, 1, 0, 2};

  for (int i = 0; i < 4; i++) {
    if (ArrowArrayViewGetUIntUnsafe(view.children[0], i) != exp_ts[i]) { rc = 100 + i; break; }
    if (ArrowArrayViewGetUIntUnsafe(view.children[1], i) != exp_code[i]) { rc = 110 + i; break; }
    if (ArrowArrayViewGetUIntUnsafe(view.children[2], i) != exp_kind[i]) { rc = 120 + i; break; }
    if (i == 1) {
      if (!ArrowArrayViewIsNull(view.children[3], i)) { rc = 131; break; }
    } else {
      double expected = (i == 0) ? 1.25 : (i == 2 ? -3.5 : 0.0);
      if (ArrowArrayViewGetDoubleUnsafe(view.children[3], i) != expected) { rc = 130 + i; break; }
    }
    if (ArrowArrayViewGetIntUnsafe(view.children[4], i) != exp_flag[i]) { rc = 140 + i; break; }
    if (i == 2) {
      if (!ArrowArrayViewIsNull(view.children[5], i)) { rc = 152; break; }
    } else {
      const char* es = (i == 0) ? "alpha" : (i == 1 ? "beta" : "delta_long");
      struct ArrowStringView sv = ArrowArrayViewGetStringUnsafe(view.children[5], i);
      if ((size_t)sv.size_bytes != strlen(es) || memcmp(sv.data, es, strlen(es)) != 0) {
        rc = 150 + i;
        break;
      }
    }
    if (ArrowArrayViewGetUIntUnsafe(view.children[6], i) != exp_cat[i]) { rc = 160 + i; break; }
  }
  // Check dictionary values
  if (rc == NANOARROW_OK) {
    struct ArrowStringView d1 = ArrowArrayViewGetStringUnsafe(view.children[6]->dictionary, 1);
    if (d1.size_bytes != 9 || memcmp(d1.data, "Follow_Up", 9) != 0) {
      rc = 170;
    }
  }

  ArrowArrayViewReset(&view);
  return rc;
}

// Decode an Arrow IPC Stream buffer (e.g. written by rnanoarrow) using C nanoarrow_ipc
// into a standard C ArrowArrayStream!
int cna_ipc_bytes_to_stream(const uint8_t* data, size_t len, struct ArrowArrayStream* out_stream) {
  struct ArrowBuffer buf;
  ArrowBufferInit(&buf);
  NANOARROW_RETURN_NOT_OK(ArrowBufferAppend(&buf, data, (int64_t)len));

  struct ArrowIpcInputStream input;
  NANOARROW_RETURN_NOT_OK(ArrowIpcInputStreamInitBuffer(&input, &buf));
  return ArrowIpcArrayStreamReaderInit(out_stream, &input, NULL);
}

// Encode any C ArrowArrayStream (e.g. exported by rnanoarrow or C nanoarrow) into
// IPC Stream bytes using C nanoarrow_ipc's ArrowIpcWriter!
int cna_stream_to_ipc_bytes(struct ArrowArrayStream* in_stream, uint8_t** out_ptr, size_t* out_len) {
  struct ArrowBuffer buf;
  ArrowBufferInit(&buf);

  struct ArrowIpcOutputStream output;
  NANOARROW_RETURN_NOT_OK(ArrowIpcOutputStreamInitBuffer(&output, &buf));

  struct ArrowIpcWriter writer;
  NANOARROW_RETURN_NOT_OK(ArrowIpcWriterInit(&writer, &output));

  struct ArrowError err;
  ArrowErrorInit(&err);
  int rc = ArrowIpcWriterWriteArrayStream(&writer, in_stream, &err);
  ArrowIpcWriterReset(&writer);
  if (rc != NANOARROW_OK) {
    ArrowBufferReset(&buf);
    return rc;
  }

  *out_len = (size_t)buf.size_bytes;
  *out_ptr = (uint8_t*)malloc(*out_len);
  if (*out_ptr == NULL) {
    ArrowBufferReset(&buf);
    return ENOMEM;
  }
  memcpy(*out_ptr, buf.data, *out_len);
  ArrowBufferReset(&buf);
  return NANOARROW_OK;
}

void cna_free_bytes(uint8_t* ptr) {
  free(ptr);
}
