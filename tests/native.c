#include <onnxruntime_c_api.h>
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const OrtApi *api;
static void check(OrtStatus *s) {
    if (s) {
        fprintf(stderr, "%s\n", api->GetErrorMessage(s));
        api->ReleaseStatus(s);
        exit(1);
    }
}
static void *predict(void *arg) {
    OrtSession *session = arg;
    OrtMemoryInfo *memory;
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
    float data[] = {1, 0, 1, 0, 2, -1};
    int64_t shape[] = {2, 3};
    OrtValue *x;
    check(api->CreateTensorWithDataAsOrtValue(memory, data, sizeof(data), shape, 2,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &x));
    const char *names[] = {"features"};
    const OrtValue *input[] = {x};
    const char *fetches[] = {"classes", "probabilities"};
    OrtValue *output[2] = {NULL, NULL};
    OrtStatus *err = api->Run(session, NULL, names, input, 0, fetches, 2, output);
    assert(err && strstr(api->GetErrorMessage(err), "missing input"));
    assert(!output[0] && !output[1]);
    api->ReleaseStatus(err);
    int64_t result[2] = {-1, -1};
    check(api->CreateTensorWithDataAsOrtValue(memory, result, sizeof(result), shape, 1,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &output[0]));
    for (int j = 0; j < 5; ++j) {
        data[0] = j % 2 ? -4 : 1;
        check(api->Run(session, NULL, names, input, 1, fetches, 2, output));
        assert(result[0] == j % 2 && result[1] == 1);
        const void *buf;
        check(api->GetTensorData(output[1], &buf));
        assert(fabsf(((const float *)buf)[3] - 0.97068777f) < 1e-6f);
        OrtTensorTypeAndShapeInfo *info;
        check(api->GetTensorTypeAndShape(output[1], &info));
        size_t count;
        check(api->GetTensorShapeElementCount(info, &count));
        assert(count == 4);
        api->ReleaseTensorTypeAndShapeInfo(info);
    }
    api->ReleaseValue(x);
    api->ReleaseValue(output[0]);
    api->ReleaseValue(output[1]);
    api->ReleaseMemoryInfo(memory);
    return NULL;
}
static void large_batch(OrtSession *session, OrtAllocator *allocator) {
    // Cross the parallel Gemm threshold with an uneven final row partition.
    const int64_t rows = 8192;
    const int64_t shape[] = {rows, 3};
    OrtValue *x;
    check(api->CreateTensorAsOrtValue(allocator, shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &x));
    void *bytes;
    check(api->GetTensorMutableData(x, &bytes));
    float *inputs = bytes;
    for (int j = 0; j < rows; ++j) {
        inputs[3 * j] = j % 2 ? -1 : 1;
        inputs[3 * j + 1] = 0;
        inputs[3 * j + 2] = 0;
    }
    const char *names[] = {"features"}, *outputs[] = {"classes"};
    const OrtValue *values[] = {x};
    OrtValue *result = NULL;
    check(api->Run(session, NULL, names, values, 1, outputs, 1, &result));
    const void *buf;
    check(api->GetTensorData(result, &buf));
    for (int j = 0; j < rows; ++j) assert(((const int64_t *)buf)[j] == j % 2);
    api->ReleaseValue(result);
    api->ReleaseValue(x);
}

static void reuse_buffers(OrtSession *session, OrtAllocator *allocator) {
    OrtMemoryInfo *memory;
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
    OrtIoBinding *binding;
    check(api->CreateIoBinding(session, &binding));
    int64_t shape[] = {2, 3};
    float data[] = {1, 0, 1, 0, 2, -1};
    int64_t classes[] = {-1, -1};
    OrtValue *x, *y;
    check(api->CreateTensorWithDataAsOrtValue(memory, data, sizeof(data), shape, 2,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &x));
    check(api->CreateTensorWithDataAsOrtValue(memory, classes, sizeof(classes), shape, 1,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &y));
    check(api->BindOutputToDevice(binding, "probabilities", memory));
    check(api->BindOutput(binding, "classes", y));
    api->ReleaseValue(y);
    check(api->BindInput(binding, "features", x));
    check(api->BindInput(binding, "features", x));
    api->ReleaseValue(x);
    char *names;
    size_t *lengths, count;
    check(api->GetBoundOutputNames(binding, allocator, &names, &lengths, &count));
    assert(count == 2 && lengths[0] == 13 && lengths[1] == 7);
    assert(!memcmp(names, "probabilitiesclasses", 20));
    check(api->AllocatorFree(allocator, names));
    check(api->AllocatorFree(allocator, lengths));
    check(api->SynchronizeBoundInputs(binding));
    check(api->RunWithBinding(session, NULL, binding));
    check(api->SynchronizeBoundOutputs(binding));
    assert(classes[0] == 0 && classes[1] == 1);
    OrtValue **previous;
    check(api->GetBoundOutputValues(binding, allocator, &previous, &count));
    assert(count == 2);
    data[0] = -4;
    check(api->RunWithBinding(session, NULL, binding));
    assert(classes[0] == 1);
    api->ClearBoundInputs(binding);
    OrtStatus *err = api->RunWithBinding(session, NULL, binding);
    assert(err && strstr(api->GetErrorMessage(err), "missing input"));
    api->ReleaseStatus(err);
    api->ClearBoundOutputs(binding);
    check(api->GetBoundOutputNames(binding, allocator, &names, &lengths, &count));
    assert(!count && !names && !lengths);
    api->ReleaseIoBinding(binding);
    const void *buf;
    check(api->GetTensorData(previous[0], &buf));
    assert(fabsf(((const float *)buf)[0] - 0.97068777f) < 1e-6f);
    api->ReleaseValue(previous[0]);
    api->ReleaseValue(previous[1]);
    check(api->AllocatorFree(allocator, previous));
    api->ReleaseMemoryInfo(memory);
}
int main(void) {
    const OrtApiBase *base = OrtGetApiBase();
    api = base->GetApi(ORT_API_VERSION);
    assert(api && !base->GetApi(ORT_API_VERSION + 1));
    OrtEnv *env;
    OrtSessionOptions *options;
    check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "test", &env));
    check(api->CreateSessionOptions(&options));
    check(api->SetIntraOpNumThreads(options, 3));
    check(api->SetSessionGraphOptimizationLevel(options, ORT_DISABLE_ALL));
    check(api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_BASIC));
    OrtSession *s = NULL;
    OrtStatus *bad = api->CreateSessionFromArray(env, "bad model", 9, options, &s);
    assert(bad && !s);
    api->ReleaseStatus(bad);
    check(api->CreateSession(env, "examples/classifier.onnx", options, &s));
    size_t count;
    check(api->SessionGetInputCount(s, &count));
    assert(count == 1);
    check(api->SessionGetOutputCount(s, &count));
    assert(count == 2);
    OrtAllocator *allocator;
    check(api->GetAllocatorWithDefaultOptions(&allocator));
    char *key;
    check(api->SessionGetInputName(s, 0, allocator, &key));
    assert(!strcmp(key, "features"));
    check(api->AllocatorFree(allocator, key));
    OrtTypeInfo *type;
    check(api->SessionGetInputTypeInfo(s, 0, &type));
    const OrtTensorTypeAndShapeInfo *tensor;
    check(api->CastTypeInfoToTensorInfo(type, &tensor));
    int64_t dims[2];
    check(api->GetDimensions(tensor, dims, 2));
    assert(dims[0] == -1 && dims[1] == 3);
    api->ReleaseTypeInfo(type);
    large_batch(s, allocator);
    reuse_buffers(s, allocator);
    pthread_t threads[4];
    for (int j = 0; j < 4; ++j) assert(!pthread_create(&threads[j], NULL, predict, s));
    for (int j = 0; j < 4; ++j) assert(!pthread_join(threads[j], NULL));
    api->ReleaseSession(s);
    api->ReleaseSessionOptions(options);
    api->ReleaseEnv(env);
    puts(base->GetVersionString());
    return 0;
}
