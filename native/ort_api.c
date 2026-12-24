/* C ABI adapter for the fixed-width tensor subset of OrtApi v24.
 * A worker owns the Blood session from model load through ReleaseSession.
 * This file handles host memory, ABI records and synchronization only.
 */
#define _POSIX_C_SOURCE 200809L
#include <onnxruntime_c_api.h>
#include "bridge.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct OrtStatus { OrtErrorCode code; char message[512]; };
struct OrtEnv { int unused; };
struct OrtSessionOptions { uint64_t block, threads; bool disable_optimization; };
struct OrtRunOptions { int unused; };
struct OrtMemoryInfo { OrtAllocatorType type; OrtMemType memory; };
struct OrtTensorTypeAndShapeInfo {
    ONNXTensorElementDataType type;
    size_t rank;
    int64_t dims[64];
};
struct OrtTypeInfo { OrtTensorTypeAndShapeInfo tensor; };
struct OrtValue {
    OrtTensorTypeAndShapeInfo tensor;
    void *data;
    size_t size;
    OrtAllocator *owner;
    atomic_size_t references;
};
typedef struct {
    char *name;
    OrtTypeInfo type;
    bool optional;
    const OrtValue *feed;
    OrtValue **fetch;
    bool created;
} Port;

struct OrtSession {
    pthread_mutex_t callers, lock;
    pthread_cond_t changed;
    pthread_t thread;
    enum { STARTING, IDLE, RUNNING, STOP, EXITED } state;
    uint8_t *model;
    size_t length;
    uint64_t block, threads;
    bool optimize;
    Port *inputs, *outputs;
    size_t ninputs, noutputs;
    OrtStatus *error;
};

static OrtStatus oom = {ORT_FAIL, "out of memory"};
static OrtStatus *status(OrtErrorCode code, const char *msg) {
    OrtStatus *s = malloc(sizeof(*s));
    if (!s) return &oom;
    s->code = code;
    snprintf(s->message, sizeof(s->message), "%s", msg);
    return s;
}
static void release_status(OrtStatus *s) { if (s != &oom) free(s); }
static OrtErrorCode error_code(const OrtStatus *s) { return s->code; }
static const char *error_message(const OrtStatus *s) { return s->message; }
#define INVALID(msg) status(ORT_INVALID_ARGUMENT, msg)
#define UNSUPPORTED(msg) status(ORT_NOT_IMPLEMENTED, msg)

static OrtMemoryInfo cpu = {OrtArenaAllocator, OrtMemTypeDefault};
static void *allocate(OrtAllocator *a, size_t n) { (void)a; return malloc(n ? n : 1); }
static void deallocate(OrtAllocator *a, void *p) { (void)a; free(p); }
static const OrtMemoryInfo *memory(const OrtAllocator *a) { (void)a; return &cpu; }
static OrtAllocator allocator = {
    .version = ORT_API_VERSION, .Alloc = allocate, .Free = deallocate, .Info = memory,
};
static OrtStatus *default_allocator(OrtAllocator **out) { *out = &allocator; return NULL; }
static OrtStatus *allocator_free(OrtAllocator *a, void *p) { a->Free(a, p); return NULL; }
static OrtStatus *allocator_alloc(OrtAllocator *a, size_t n, void **out) {
    *out = a->Alloc(a, n);
    return *out ? NULL : &oom;
}
static OrtStatus *cpu_memory(OrtAllocatorType type, OrtMemType mt, OrtMemoryInfo **out) {
    *out = malloc(sizeof(**out));
    if (!*out) return &oom;
    **out = (OrtMemoryInfo){type, mt};
    return NULL;
}
static OrtStatus *create_env(OrtLoggingLevel level, const char *name, OrtEnv **out) {
    (void)level; (void)name;
    *out = calloc(1, sizeof(**out));
    return *out ? NULL : &oom;
}
static OrtStatus *options(OrtSessionOptions **out) {
    *out = calloc(1, sizeof(**out));
    return *out ? NULL : &oom;
}
static OrtStatus *run_options(OrtRunOptions **out) {
    *out = calloc(1, sizeof(**out));
    return *out ? NULL : &oom;
}
static OrtStatus *intra_threads(OrtSessionOptions *opts, int threads) {
    if (threads < 0) return INVALID("negative worker count");
    opts->threads = (uint64_t)threads;
    return NULL;
}
static OrtStatus *optimization(OrtSessionOptions *opts, GraphOptimizationLevel level) {
    if (level != ORT_DISABLE_ALL && level != ORT_ENABLE_BASIC)
        return UNSUPPORTED("only the basic graph optimizer is available");
    opts->disable_optimization = level == ORT_DISABLE_ALL;
    return NULL;
}
static OrtStatus *config(OrtSessionOptions *opts, const char *key, const char *value) {
    if (strcmp(key, "onnxrt.nchwc_block")) return UNSUPPORTED("unknown configuration key");
    if (strcmp(value, "8") && strcmp(value, "16")) return INVALID("expected 8 or 16");
    opts->block = (uint64_t)atoi(value);
    return NULL;
}

static OrtStatus *elements(const OrtTensorTypeAndShapeInfo *t, size_t *out) {
    *out = 1;
    for (size_t j = 0; j < t->rank; ++j) {
        if (t->dims[j] < 0 || (t->dims[j] && *out > SIZE_MAX / (size_t)t->dims[j]))
            return INVALID("invalid tensor dimensions");
        *out *= (size_t)t->dims[j];
    }
    return NULL;
}
static OrtStatus *tensor(OrtAllocator *owner, void *data, size_t size,
                         const int64_t *dims, size_t rank, ONNXTensorElementDataType type, OrtValue **out) {
    static const unsigned bits[] = {
        0,32,8,8,16,16,32,64,0,8,16,64,32,64,64,128,16,8,8,8,8,4,4,4,8,2,2
    };
    *out = NULL;
    if (rank > 64 || (rank && !dims)) return INVALID("invalid tensor rank");
    if ((unsigned)type >= sizeof(bits)/sizeof(*bits) || !bits[type]) return UNSUPPORTED("unsupported tensor type");
    OrtTensorTypeAndShapeInfo info = {.type = type, .rank = rank};
    if (rank) memcpy(info.dims, dims, 8 * rank);
    size_t count;
    OrtStatus *err = elements(&info, &count);
    if (err) return err;
    if (count > 134217728) return INVALID("tensor is too large");
    size_t bytes = (count * bits[type] + 7) / 8;
    if (!owner && (bytes > size || (bytes && !data))) return INVALID("input buffer is too small");
    OrtValue *v = malloc(sizeof(*v));
    if (!v) return &oom;
    if (owner) {
        data = owner->Alloc(owner, bytes ? bytes : 1);
        if (!data) { free(v); return &oom; }
    }
    *v = (OrtValue){info, data, bytes, owner, 1};
    *out = v;
    return NULL;
}
static OrtStatus *wrap(const OrtMemoryInfo *mem, void *data, size_t size, const int64_t *dims,
                       size_t rank, ONNXTensorElementDataType type, OrtValue **out) {
    (void)mem;
    return tensor(NULL, data, size, dims, rank, type, out);
}
static OrtStatus *new_tensor(OrtAllocator *a, const int64_t *dims, size_t rank,
                             ONNXTensorElementDataType type, OrtValue **out) {
    return tensor(a, NULL, 0, dims, rank, type, out);
}
static OrtValue *retain(const OrtValue *v) {
    OrtValue *value = (OrtValue *)v;
    if (value) atomic_fetch_add_explicit(&value->references, 1, memory_order_relaxed);
    return value;
}
static void release_value(OrtValue *v) {
    if (!v || atomic_fetch_sub_explicit(&v->references, 1, memory_order_acq_rel) != 1) return;
    if (v->owner) v->owner->Free(v->owner, v->data);
    free(v);
}
static OrtStatus *is_tensor(const OrtValue *v, int *out) { *out = v != NULL; return NULL; }
static OrtStatus *data_rw(OrtValue *v, void **p) { *p = v->data; return NULL; }
static OrtStatus *data_ro(const OrtValue *v, const void **p) { *p = v->data; return NULL; }
static OrtStatus *data_size(const OrtValue *v, size_t *p) { *p = v->size; return NULL; }
static OrtStatus *shape(const OrtValue *v, OrtTensorTypeAndShapeInfo **out) {
    *out = malloc(sizeof(**out));
    if (!*out) return &oom;
    **out = v->tensor;
    return NULL;
}
static OrtStatus *rank_of(const OrtTensorTypeAndShapeInfo *t, size_t *out) { *out = t->rank; return NULL; }
static OrtStatus *dimensions(const OrtTensorTypeAndShapeInfo *t, int64_t *out, size_t n) {
    if (n < t->rank) return INVALID("shape buffer is too small");
    if (t->rank) memcpy(out, t->dims, t->rank * 8);
    return NULL;
}
static OrtStatus *dtype(const OrtTensorTypeAndShapeInfo *t, ONNXTensorElementDataType *out) {
    *out = t->type;
    return NULL;
}
static OrtStatus *cast_tensor(const OrtTypeInfo *t, const OrtTensorTypeAndShapeInfo **out) {
    *out = &t->tensor;
    return NULL;
}
static OrtStatus *onnx_type(const OrtTypeInfo *t, enum ONNXType *out) {
    (void)t; *out = ONNX_TYPE_TENSOR; return NULL;
}
static OrtStatus *port_name(const Port *p, size_t n, size_t i, OrtAllocator *a, char **out) {
    if (i >= n) return INVALID("port index out of bounds");
    size_t len = strlen(p[i].name) + 1;
    *out = a->Alloc(a, len);
    if (!*out) return &oom;
    memcpy(*out, p[i].name, len);
    return NULL;
}
static OrtStatus *port_type(const Port *p, size_t n, size_t i, OrtTypeInfo **out) {
    if (i >= n) return INVALID("port index out of bounds");
    *out = malloc(sizeof(**out));
    if (!*out) return &oom;
    **out = p[i].type;
    return NULL;
}
static OrtStatus *input_count(const OrtSession *s, size_t *n) { *n = s->ninputs; return NULL; }
static OrtStatus *output_count(const OrtSession *s, size_t *n) { *n = s->noutputs; return NULL; }
static OrtStatus *input_name(const OrtSession *s, size_t i, OrtAllocator *a, char **out) {
    return port_name(s->inputs, s->ninputs, i, a, out);
}
static OrtStatus *output_name(const OrtSession *s, size_t i, OrtAllocator *a, char **out) {
    return port_name(s->outputs, s->noutputs, i, a, out);
}
static OrtStatus *input_type(const OrtSession *s, size_t i, OrtTypeInfo **out) {
    return port_type(s->inputs, s->ninputs, i, out);
}
static OrtStatus *output_type(const OrtSession *s, size_t i, OrtTypeInfo **out) {
    return port_type(s->outputs, s->noutputs, i, out);
}

/* Worker callbacks. Only the worker accesses the current run's buffers
 * between the two transitions protected by the session mutex. */
bool obb_signature(uint64_t ctx, bool output, const uint8_t *name, size_t len,
                   int64_t type, const int64_t *dims, size_t rank, bool optional) {
    OrtSession *s = (OrtSession *)(uintptr_t)ctx;
    Port **list = output ? &s->outputs : &s->inputs;
    size_t *count = output ? &s->noutputs : &s->ninputs;
    if (rank > 64 || memchr(name, 0, len)) return false;
    Port *ports = realloc(*list, (*count + 1) * sizeof(Port));
    if (!ports) return false;
    *list = ports;
    Port *p = &ports[(*count)++];
    *p = (Port){.name = strndup((const char *)name, len), .optional = optional};
    p->type.tensor.rank = rank;
    p->type.tensor.type = (ONNXTensorElementDataType)type;
    if (rank) memcpy(p->type.tensor.dims, dims, rank * 8);
    return p->name != NULL;
}
bool obb_next(uint64_t ctx) {
    OrtSession *s = (OrtSession *)(uintptr_t)ctx;
    pthread_mutex_lock(&s->lock);
    s->state = IDLE;
    pthread_cond_broadcast(&s->changed);
    while (s->state == IDLE) pthread_cond_wait(&s->changed, &s->lock);
    bool run = s->state == RUNNING;
    pthread_mutex_unlock(&s->lock);
    return run;
}
int64_t obb_shape(uint64_t ctx, uint64_t i, uint64_t *dims, size_t cap, uint64_t *size, size_t count) {
    OrtSession *s = (OrtSession *)(uintptr_t)ctx;
    const OrtValue *v = s->inputs[i].feed;
    if (!v) return -1;
    if (v->tensor.rank > cap || !count) return -2;
    *size = v->size;
    memcpy(dims, v->tensor.dims, v->tensor.rank * 8);
    return (int64_t)v->tensor.rank;
}
bool obb_copy(uint64_t ctx, uint64_t i, uint8_t *data, size_t n) {
    OrtSession *s = (OrtSession *)(uintptr_t)ctx;
    const OrtValue *v = s->inputs[i].feed;
    if (v->size != n) return false;
    if (n) memcpy(data, v->data, n);
    return true;
}
bool obb_requested(uint64_t ctx, uint64_t i) {
    OrtSession *s = (OrtSession *)(uintptr_t)ctx;
    return s->outputs[i].fetch != NULL;
}
bool obb_output(uint64_t ctx, uint64_t i, int64_t type, const uint64_t *dims, size_t rank,
                const uint8_t *data, size_t n) {
    OrtSession *s = (OrtSession *)(uintptr_t)ctx;
    Port *p = &s->outputs[i];
    if (!p->fetch) return false;
    if (!*p->fetch) {
        OrtStatus *err = new_tensor(&allocator, (const int64_t *)dims, rank, (ONNXTensorElementDataType)type, p->fetch);
        if (err) { release_status(err); return false; }
        p->created = true;
    }
    OrtValue *v = *p->fetch;
    if (v->tensor.type != type || v->size != n || v->tensor.rank != rank ||
        (rank && memcmp(v->tensor.dims, dims, rank * 8))) return false;
    if (n) memcpy(v->data, data, n);
    return true;
}
void obb_error(uint64_t ctx, const uint8_t *text, size_t len) {
    OrtSession *s = (OrtSession *)(uintptr_t)ctx;
    release_status(s->error);
    s->error = status(ORT_FAIL, "");
    if (s->error != &oom) {
        if (len >= sizeof(s->error->message)) len = sizeof(s->error->message) - 1;
        if (len) memcpy(s->error->message, text, len);
        s->error->message[len] = 0;
    }
}
static void *worker(void *opaque) {
    OrtSession *s = opaque;
    int rc = obb_serve((uintptr_t)s, s->model, s->length, s->block, s->optimize, s->threads);
    if (rc == 0 && blood_last_trap_code()) s->error = status(ORT_RUNTIME_EXCEPTION, blood_last_trap_msg());
    if (rc != 1 && !s->error) s->error = UNSUPPORTED("expected dense numeric inputs and outputs");
    pthread_mutex_lock(&s->lock);
    s->state = EXITED;
    pthread_cond_broadcast(&s->changed);
    pthread_mutex_unlock(&s->lock);
    return NULL;
}
static void destroy_session(OrtSession *s) {
    for (size_t i = 0; i < s->ninputs; ++i) free(s->inputs[i].name);
    for (size_t i = 0; i < s->noutputs; ++i) free(s->outputs[i].name);
    free(s->inputs);
    free(s->outputs);
    free(s->model);
    release_status(s->error);
    pthread_cond_destroy(&s->changed);
    pthread_mutex_destroy(&s->lock);
    pthread_mutex_destroy(&s->callers);
    free(s);
}
static void release_session(OrtSession *s) {
    if (!s) return;
    pthread_mutex_lock(&s->callers);
    pthread_mutex_lock(&s->lock);
    if (s->state == IDLE) {
        s->state = STOP;
        pthread_cond_broadcast(&s->changed);
    }
    pthread_mutex_unlock(&s->lock);
    pthread_join(s->thread, NULL);
    pthread_mutex_unlock(&s->callers);
    destroy_session(s);
}

static OrtStatus *from_array(const OrtEnv *env, const void *model, size_t n,
                             const OrtSessionOptions *opts, OrtSession **out) {
    (void)env;
    *out = NULL;
    if (!model || !n || n > INT32_MAX) return INVALID("invalid model size");
    OrtSession *s = calloc(1, sizeof(*s));
    if (!s) return &oom;
    s->model = malloc(n);
    if (!s->model) { free(s); return &oom; }
    memcpy(s->model, model, n);
    s->length = n;
    s->block = opts ? opts->block : 0;
    s->threads = opts && opts->threads ? opts->threads : 1;
    s->optimize = !opts || !opts->disable_optimization;
    if (pthread_mutex_init(&s->callers, NULL)) goto fail;
    if (pthread_mutex_init(&s->lock, NULL)) { pthread_mutex_destroy(&s->callers); goto fail; }
    if (pthread_cond_init(&s->changed, NULL)) {
        pthread_mutex_destroy(&s->callers); pthread_mutex_destroy(&s->lock); goto fail;
    }
    if (pthread_create(&s->thread, NULL, worker, s)) {
        destroy_session(s);
        return status(ORT_FAIL, "cannot start session worker");
    }
    pthread_mutex_lock(&s->lock);
    while (s->state == STARTING) pthread_cond_wait(&s->changed, &s->lock);
    OrtStatus *err = s->error;
    s->error = NULL;
    pthread_mutex_unlock(&s->lock);
    if (err) release_session(s);
    else *out = s;
    return err;
fail:
    free(s->model);
    free(s);
    return status(ORT_FAIL, "cannot initialize session synchronization");
}
static OrtStatus *from_path(const OrtEnv *env, const char *path, const OrtSessionOptions *opts, OrtSession **out) {
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return status(ORT_NO_SUCHFILE, "cannot open model");
    long length;
    if (fseek(f, 0, SEEK_END) || (length = ftell(f)) <= 0 || length > INT32_MAX || fseek(f, 0, SEEK_SET)) {
        fclose(f); return INVALID("invalid file length");
    }
    void *bytes = malloc((size_t)length);
    if (!bytes) { fclose(f); return &oom; }
    size_t read = fread(bytes, 1, (size_t)length, f);
    fclose(f);
    OrtStatus *err = read == (size_t)length ? from_array(env, bytes, read, opts, out) : status(ORT_FAIL, "read failed");
    free(bytes);
    return err;
}
static Port *find(Port *ports, size_t count, const char *name) {
    for (size_t i = 0; i < count; ++i)
        if (name && !strcmp(ports[i].name, name)) return &ports[i];
    return NULL;
}
static OrtStatus *run(OrtSession *s, const OrtRunOptions *opts, const char *const *names,
                      const OrtValue *const *feeds, size_t n, const char *const *fetches, size_t m, OrtValue **out) {
    (void)opts;
    if (!m || !out || !fetches || (n && (!names || !feeds))) return INVALID("missing buffers");
    pthread_mutex_lock(&s->callers);
    pthread_mutex_lock(&s->lock);
    OrtStatus *err = NULL;
    if (s->state != IDLE) { err = status(ORT_FAIL, "session worker unavailable"); goto done; }
    for (size_t i = 0; i < n; ++i) {
        Port *p = find(s->inputs, s->ninputs, names[i]);
        if (!p || p->feed || !feeds[i] || feeds[i]->tensor.type != p->type.tensor.type) {
            err = INVALID("unknown, duplicate or mistyped input"); goto done;
        }
        p->feed = feeds[i];
    }
    for (size_t i = 0; i < m; ++i) {
        Port *p = find(s->outputs, s->noutputs, fetches[i]);
        if (!p || p->fetch) { err = INVALID("unknown or duplicate output"); goto done; }
        p->fetch = out + i;
    }
    s->state = RUNNING;
    pthread_cond_broadcast(&s->changed);
    while (s->state == RUNNING) pthread_cond_wait(&s->changed, &s->lock);
    err = s->error;
    s->error = NULL;
done:
    for (size_t i = 0; i < s->ninputs; ++i) s->inputs[i].feed = NULL;
    for (size_t i = 0; i < s->noutputs; ++i) {
        Port *p = &s->outputs[i];
        if (err && p->created) { release_value(*p->fetch); *p->fetch = NULL; }
        p->fetch = NULL;
        p->created = false;
    }
    pthread_mutex_unlock(&s->lock);
    pthread_mutex_unlock(&s->callers);
    return err;
}

/* Keep bindings in insertion order. Retain the handles so an application
 * may release its OrtValues after binding. External data remains caller-owned. */
struct OrtIoBinding {
    OrtSession *session;
    const char **inputs, **outputs;
    const OrtValue **feeds;
    OrtValue **values;
    bool *dynamic;
    size_t nin, nout;
};
static void clear_inputs(OrtIoBinding *b) {
    for (size_t j = 0; j < b->nin; ++j) release_value((OrtValue *)b->feeds[j]);
    b->nin = 0;
}
static void clear_outputs(OrtIoBinding *b) {
    for (size_t j = 0; j < b->nout; ++j) release_value(b->values[j]);
    b->nout = 0;
}
static void release_binding(OrtIoBinding *b) {
    if (!b) return;
    clear_inputs(b);
    clear_outputs(b);
    free(b->inputs);
    free(b->outputs);
    free(b->feeds);
    free(b->values);
    free(b->dynamic);
    free(b);
}
static OrtStatus *new_binding(OrtSession *s, OrtIoBinding **out) {
    *out = NULL;
    OrtIoBinding *b = calloc(1, sizeof(*b));
    if (!b) return &oom;
    b->session = s;
    size_t n = s->ninputs ? s->ninputs : 1;
    b->inputs = calloc(n, sizeof(*b->inputs));
    b->feeds = calloc(n, sizeof(*b->feeds));
    b->outputs = calloc(s->noutputs, sizeof(*b->outputs));
    b->values = calloc(s->noutputs, sizeof(*b->values));
    b->dynamic = calloc(s->noutputs, sizeof(*b->dynamic));
    if (!b->inputs || !b->outputs || !b->feeds || !b->values || !b->dynamic) {
        release_binding(b);
        return &oom;
    }
    *out = b;
    return NULL;
}
static OrtStatus *bind_input(OrtIoBinding *b, const char *name, const OrtValue *v) {
    Port *p = find(b->session->inputs, b->session->ninputs, name);
    if (!p || !v || v->tensor.type != p->type.tensor.type) return INVALID("unknown or mistyped input");
    size_t j = 0;
    while (j < b->nin && b->inputs[j] != p->name) ++j;
    retain(v);
    if (j == b->nin) b->inputs[b->nin++] = p->name;
    else release_value((OrtValue *)b->feeds[j]);
    b->feeds[j] = v;
    return NULL;
}
static OrtStatus *bind_output(OrtIoBinding *b, const char *name, const OrtValue *v) {
    Port *p = find(b->session->outputs, b->session->noutputs, name);
    if (!p || (v && v->tensor.type != p->type.tensor.type)) return INVALID("unknown or mistyped output");
    size_t j = 0;
    while (j < b->nout && b->outputs[j] != p->name) ++j;
    OrtValue *next = retain(v);
    if (j == b->nout) b->outputs[b->nout++] = p->name;
    else release_value(b->values[j]);
    b->values[j] = next;
    b->dynamic[j] = !v;
    return NULL;
}
static OrtStatus *bind_device(OrtIoBinding *b, const char *name, const OrtMemoryInfo *memory_info) {
    if (!memory_info) return INVALID("missing CPU memory info");
    return bind_output(b, name, NULL);
}
static OrtStatus *run_bound(OrtSession *s, const OrtRunOptions *opts, const OrtIoBinding *b) {
    if (b->session != s) return INVALID("binding belongs to another session");
    for (size_t j = 0; j < b->nout; ++j) {
        if (b->dynamic[j]) {
            release_value(b->values[j]);
            b->values[j] = NULL;
        }
    }
    return run(s, opts, b->inputs, b->feeds, b->nin, b->outputs, b->nout, b->values);
}
static OrtStatus *bound_names(const OrtIoBinding *b, OrtAllocator *a, char **buffer, size_t **sizes, size_t *n) {
    *buffer = NULL;
    *sizes = NULL;
    *n = 0;
    if (!b->nout) return NULL;
    size_t bytes = 0;
    for (size_t j = 0; j < b->nout; ++j) bytes += strlen(b->outputs[j]);
    size_t *lengths = a->Alloc(a, b->nout * sizeof(size_t));
    if (!lengths) return &oom;
    char *result = a->Alloc(a, bytes);
    if (!result) { a->Free(a, lengths); return &oom; }
    size_t offset = 0;
    for (size_t j = 0; j < b->nout; ++j) {
        lengths[j] = strlen(b->outputs[j]);
        memcpy(result + offset, b->outputs[j], lengths[j]);
        offset += lengths[j];
    }
    *buffer = result;
    *sizes = lengths;
    *n = b->nout;
    return NULL;
}
static OrtStatus *bound_values(const OrtIoBinding *b, OrtAllocator *a, OrtValue ***values, size_t *n) {
    *values = NULL;
    *n = 0;
    if (!b->nout) return NULL;
    for (size_t j = 0; j < b->nout; ++j)
        if (!b->values[j]) return INVALID("run the binding before reading its outputs");
    OrtValue **result = a->Alloc(a, b->nout * sizeof(*result));
    if (!result) return &oom;
    for (size_t j = 0; j < b->nout; ++j) result[j] = retain(b->values[j]);
    *values = result;
    *n = b->nout;
    return NULL;
}
// The CPU bridge completes memory transfers before returning from Run.
static OrtStatus *synchronize(OrtIoBinding *b) { (void)b; return NULL; }

#define RELEASE(T) static void release_##T(Ort##T *v) { free(v); }
RELEASE(Env)
RELEASE(SessionOptions)
RELEASE(RunOptions)
RELEASE(MemoryInfo)
RELEASE(TypeInfo)
RELEASE(TensorTypeAndShapeInfo)

static const OrtApi api = {
    .CreateStatus = status, .GetErrorCode = error_code, .GetErrorMessage = error_message,
    .ReleaseStatus = release_status, .CreateEnv = create_env, .ReleaseEnv = release_Env,
    .CreateSessionOptions = options, .ReleaseSessionOptions = release_SessionOptions,
    .SetSessionGraphOptimizationLevel = optimization, .SetIntraOpNumThreads = intra_threads,
    .AddSessionConfigEntry = config, .CreateRunOptions = run_options, .ReleaseRunOptions = release_RunOptions,
    .CreateSession = from_path, .CreateSessionFromArray = from_array, .ReleaseSession = release_session,
    .CreateIoBinding = new_binding, .ReleaseIoBinding = release_binding,
    .BindInput = bind_input, .BindOutput = bind_output, .BindOutputToDevice = bind_device,
    .GetBoundOutputNames = bound_names, .GetBoundOutputValues = bound_values,
    .ClearBoundInputs = clear_inputs, .ClearBoundOutputs = clear_outputs,
    .SynchronizeBoundInputs = synchronize, .SynchronizeBoundOutputs = synchronize,
    .RunWithBinding = run_bound,
    .Run = run, .SessionGetInputCount = input_count, .SessionGetOutputCount = output_count,
    .SessionGetInputName = input_name, .SessionGetOutputName = output_name,
    .SessionGetInputTypeInfo = input_type, .SessionGetOutputTypeInfo = output_type,
    .CastTypeInfoToTensorInfo = cast_tensor, .GetOnnxTypeFromTypeInfo = onnx_type,
    .GetAllocatorWithDefaultOptions = default_allocator, .AllocatorAlloc = allocator_alloc, .AllocatorFree = allocator_free,
    .CreateCpuMemoryInfo = cpu_memory, .ReleaseMemoryInfo = release_MemoryInfo,
    .CreateTensorWithDataAsOrtValue = wrap, .CreateTensorAsOrtValue = new_tensor, .IsTensor = is_tensor,
    .GetTensorMutableData = data_rw, .GetTensorData = data_ro, .GetTensorSizeInBytes = data_size,
    .GetTensorTypeAndShape = shape, .GetDimensionsCount = rank_of, .GetDimensions = dimensions,
    .GetTensorElementType = dtype, .GetTensorShapeElementCount = elements,
    .ReleaseValue = release_value, .ReleaseTypeInfo = release_TypeInfo,
    .ReleaseTensorTypeAndShapeInfo = release_TensorTypeAndShapeInfo,
};
static const OrtApi *get_api(uint32_t version) { return version == ORT_API_VERSION ? &api : NULL; }
static const char *version(void) { return "onnxrt-blood 0.2.0 (OrtApi 24 subset)"; }
const OrtApiBase *OrtGetApiBase(void) {
    static const OrtApiBase base = {get_api, version};
    return &base;
}
