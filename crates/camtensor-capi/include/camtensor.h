/*
 * camtensor C API: camera streams to inference-ready tensors.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Link against the `camtensor_c` shared library (camtensor_c.dll / libcamtensor_c.so)
 * built from crates/camtensor-capi.
 *
 *   ct_engine *e = ct_engine_from_file("camtensor.yaml");
 *   ct_batch *b;
 *   while (ct_engine_recv(e, "detector", -1, &b) == CT_OK) {
 *       ct_tensor t; ct_batch_tensor(b, &t);   // t.data = CUDA or host pointer
 *       ... run inference on t ...
 *       ct_batch_free(b);                       // returns the buffer to the pool
 *   }
 *   ct_engine_free(e);
 *
 * All functions are thread-safe. Error details: ct_last_error() (thread-local).
 */
#ifndef CAMTENSOR_H
#define CAMTENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CT_OK 0
#define CT_TIMEOUT 1
#define CT_CLOSED 2
#define CT_ERROR (-1)
#define CT_INVALID (-2)
#define CT_NOT_FOUND (-3)

/* DLPack-compatible device types. */
#define CT_DEVICE_CPU 1
#define CT_DEVICE_CUDA 2

/* Element types. */
#define CT_DTYPE_U8 0
#define CT_DTYPE_F16 1
#define CT_DTYPE_F32 2

typedef struct CtEngine ct_engine;
typedef struct CtBatch ct_batch;
typedef struct CtClip ct_clip;

typedef struct ct_tensor {
    int32_t device_type;   /* CT_DEVICE_* */
    int32_t device_id;     /* CUDA ordinal */
    int32_t dtype;         /* CT_DTYPE_* */
    int32_t ndim;          /* always 4 */
    int64_t shape[4];      /* NCHW or NHWC */
    int64_t strides[4];    /* in elements */
    uint64_t data;         /* host pointer or CUdeviceptr; fully written when delivered */
    uint64_t nbytes;
} ct_tensor;

typedef struct ct_item {
    const char *stream_id;      /* valid until ct_batch_free */
    uint64_t seq;
    int64_t pts;                /* 90 kHz */
    int32_t valid;              /* 0 for padding slots */
    int32_t keyframe;
    uint32_t src_width;         /* camera size, also when decode_size shrinks the decoded frame */
    uint32_t src_height;
    float transform[6];         /* continuous dst_from_src affine (camera pixels): x' = a x + b y + c, y' = d x + e y + f */
    uint64_t capture_time_ns;   /* 0 if unknown (RTCP) */
    uint64_t recv_time_ns;
    uint64_t ready_time_ns;
    uint64_t dropped_since_last;
    int64_t rtp_timestamp;      /* RTP timestamp sent by the camera/server (RTSP), -1 if unknown */
} ct_item;

/* Coordinates of published boxes and keypoints. */
#define CT_COORDS_TENSOR 0      /* pixels of the output tensor (default) */
#define CT_COORDS_SOURCE 1      /* pixels of the source frame */
#define CT_COORDS_NORMALIZED 2  /* fractions (0..1) of the source frame */

/* One detection for ct_batch_publish. Optional fields: score < 0, class_id < 0,
 * track_id < 0, label NULL, keypoints NULL / num_keypoints 0, attributes_json NULL. */
typedef struct ct_object {
    float box[4];                /* x1, y1, x2, y2 */
    float score;
    int32_t class_id;
    const char *label;           /* class name */
    int64_t track_id;
    const float *keypoints;      /* num_keypoints * keypoint_dims floats */
    uint32_t num_keypoints;
    uint32_t keypoint_dims;      /* 2 (x, y) or 3 (x, y, score) */
    const char *attributes_json; /* JSON object, e.g. {"helmet": true} */
} ct_object;

const char *ct_version(void);
const char *ct_last_error(void);

/* Create from a YAML/JSON string (NULL = empty config) or a file. NULL on error. */
ct_engine *ct_engine_new(const char *config_yaml);
ct_engine *ct_engine_from_file(const char *path);
void ct_engine_free(ct_engine *engine);

/* Configure at runtime with JSON (same schema as the YAML config). */
int ct_engine_add_output_json(const ct_engine *engine, const char *name, const char *output_json);
int ct_engine_add_stream_json(const ct_engine *engine, const char *stream_json);
int ct_engine_remove_stream(const ct_engine *engine, const char *stream_id);
int ct_engine_force_active(const ct_engine *engine, const char *stream_id, double seconds);

/* Wait for a batch; timeout_ms < 0 waits forever. Returns CT_OK, CT_TIMEOUT, CT_CLOSED or an error. */
int ct_engine_recv(const ct_engine *engine, const char *output, int timeout_ms, ct_batch **out);
/* Multi-GPU: only batches produced on `device` ("cuda:1", "cpu", ...). */
int ct_engine_recv_device(const ct_engine *engine, const char *output, const char *device,
                          int timeout_ms, ct_batch **out);
size_t ct_batch_len(const ct_batch *batch);
int ct_batch_tensor(const ct_batch *batch, ct_tensor *out);
int ct_batch_item(const ct_batch *batch, size_t index, ct_item *out);
void ct_batch_free(ct_batch *batch);

/* JPEG of the frame kept with item `index` (output needs keep_frame).
 * max_width 0 keeps the decoded size (the camera's unless the stream sets decode_size). Free *out with ct_bytes_free(*out, *out_len). */
int ct_batch_snapshot(const ct_engine *engine, const ct_batch *batch, size_t index, int quality,
                      uint32_t max_width, uint8_t **out, size_t *out_len);
void ct_bytes_free(uint8_t *p, size_t len);

/* Metadata channel: publish a model's results for item `index` of a batch. Boxes and
 * keypoints are converted to normalised source coordinates with the item's transform and
 * sent to WebSocket / MQTT subscribers (never blocks). extra_json may be NULL. */
int ct_batch_publish(const ct_engine *engine, const ct_batch *batch, size_t index,
                     const ct_object *objects, size_t count, int coords, const char *extra_json);
/* Same with the objects as a JSON array: [{"box": [x1, y1, x2, y2], "score": 0.9,
 * "class": "person", "class_id": 0, "track_id": 7, "keypoints": [[x, y, s]], "attributes": {}}]. */
int ct_batch_publish_json(const ct_engine *engine, const ct_batch *batch, size_t index,
                          const char *objects_json, int coords, const char *extra_json);
/* In-process WebSocket server for published metadata (ws://<listen>/v1/metadata).
 * token may be NULL (loopback only unless insecure != 0). *out_port (optional) gets the port. */
int ct_engine_serve_metadata(const ct_engine *engine, const char *listen, const char *token,
                             int insecure, uint16_t *out_port);

/* Event clips without re-encoding (docs/recording.md).
 * Starts a clip of stream_id (or extends the one being recorded) and returns at once:
 * the pre-event buffer from the last keyframe at or before now - pre_s, then post_s seconds
 * of live video. pre_s / post_s < 0 use the stream's record settings; reason may be NULL.
 * *out_clip (may be NULL) gets a handle to free with ct_clip_free. */
int ct_engine_record_clip(const ct_engine *engine, const char *stream_id, double pre_s,
                          double post_s, const char *reason, ct_clip **out_clip);
/* Path of the clip's (first) MP4 file; valid until ct_clip_free. Exists once the clip is done. */
const char *ct_clip_path(const ct_clip *clip);
/* Wait until the clip is written (timeout_ms < 0 waits forever): CT_OK, CT_TIMEOUT or an error.
 * *out_info_json (may be NULL) gets the summary (files, frames, duration_s, ...): ct_string_free. */
int ct_clip_wait(const ct_clip *clip, int timeout_ms, char **out_info_json);
void ct_clip_free(ct_clip *clip);
/* Finished clip files (name, bytes, modified_ns) as a JSON array; free with ct_string_free. */
char *ct_engine_list_clips_json(const ct_engine *engine);

/* Statistics as JSON; free with ct_string_free. */
char *ct_engine_stats_json(const ct_engine *engine);
void ct_string_free(char *s);

/* ONVIF cameras found by WS-Discovery within timeout_s seconds, as a JSON array.
 * With user/password (may be NULL) also device information, profiles and stream URIs.
 * Free with ct_string_free; NULL on error. Streams: "onvif://user:pass@host/?profile=<token>",
 * TLS options of rtsps:// streams go in the stream JSON ("tls": {"fingerprint": ...}). */
char *ct_discover_onvif_json(double timeout_s, const char *user, const char *password);

#ifdef __cplusplus
}
#endif

#endif /* CAMTENSOR_H */
