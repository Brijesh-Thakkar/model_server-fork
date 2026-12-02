//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//*****************************************************************************
#pragma once

#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <utility>

#include <spdlog/spdlog.h>

#include "absl/status/status.h"

namespace ovms {

class ExecutorFailureState {
public:
    using Callback = std::function<void(const std::string&)>;

private:
    mutable std::mutex mutex;
    bool failed{false};
    std::string reason;
    Callback callback;

public:
    // Returns true only for the call that moved the state from healthy to failed.
    bool markFailed(std::string failureReason) {
        std::lock_guard<std::mutex> lock(mutex);
        if (failed) {
            return false;
        }
        failed = true;
        reason = std::move(failureReason);
        return true;
    }

    bool isFailed() const {
        std::lock_guard<std::mutex> lock(mutex);
        return failed;
    }

    std::string getReason() const {
        std::lock_guard<std::mutex> lock(mutex);
        return reason;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mutex);
        failed = false;
        reason.clear();
    }

    // The callback survives reset(). If the executor has already failed it is called right away.
    void setCallback(Callback newCallback) {
        std::string failureReason;
        Callback toCall;
        {
            std::lock_guard<std::mutex> lock(mutex);
            callback = std::move(newCallback);
            if (failed) {
                failureReason = reason;
                toCall = callback;
            }
        }
        if (toCall) {
            toCall(failureReason);
        }
    }

    void notifyFailed() const {
        std::string failureReason;
        Callback toCall;
        {
            std::lock_guard<std::mutex> lock(mutex);
            failureReason = reason;
            toCall = callback;
        }
        if (toCall) {
            toCall(failureReason);
        }
    }
};

// Completes a request with failure. Safe to call for a request whose readySignal was already set.
template <typename Context>
void failRequest(Context& context) {
    context.success = false;
    context.executorFailed = true;
    try {
        context.readySignal.set_value();
    } catch (const std::future_error&) {
    }
    context.deltaChannel.signalComplete();
}

// Caller must hold the mutex guarding the queue.
template <typename Request>
size_t failQueuedRequests(std::queue<Request>& requests) {
    size_t failedRequests = 0;
    while (!requests.empty()) {
        failRequest(*requests.front());
        requests.pop();
        ++failedRequests;
    }
    return failedRequests;
}

// Status for a request that was completed with failure: unavailable if the executor itself failed.
template <typename Context>
absl::Status requestFailureStatus(const Context& context) {
    if (context.executorFailed) {
        return absl::UnavailableError("Request failed because the executor has failed");
    }
    return absl::InvalidArgumentError("Request processing failed, check its correctness.");
}

template <typename ExecutorWrapperT>
absl::Status executorFailedStatus(const ExecutorWrapperT& wrapper) {
    return absl::UnavailableError("Executor has failed: " + wrapper.failureReason());
}

inline void flushExecutorLogs(const std::shared_ptr<spdlog::logger>& logger) {
    if (logger) {
        logger->flush();
    }
    if (auto defaultLogger = spdlog::default_logger()) {
        defaultLogger->flush();
    }
}

// Marks the executor as failed and completes every queued and in-flight request with failure.
// Marking and draining happen under queueMutex, so a request that is added later observes the failed state.
// It does not depend on how the executor thread terminates.
template <typename Request>
size_t failExecutor(const std::shared_ptr<spdlog::logger>& logger, ExecutorFailureState& state, std::mutex& queueMutex,
    std::queue<Request>& requests, const std::string& reason) {
    size_t failedRequests = 0;
    bool transitioned = false;
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        transitioned = state.markFailed(reason);
        failedRequests = failQueuedRequests(requests);
    }
    if (logger) {
        SPDLOG_LOGGER_ERROR(logger, "Executor failed: {}. Failed {} pending requests, new requests will be rejected.", reason, failedRequests);
    }
    flushExecutorLogs(logger);
    if (transitioned) {
        state.notifyFailed();
    }
    return failedRequests;
}

// For executors without own request queue, whose in-flight requests are failed by the pipeline itself.
inline void failExecutor(const std::shared_ptr<spdlog::logger>& logger, ExecutorFailureState& state, const std::string& reason) {
    const bool transitioned = state.markFailed(reason);
    if (logger) {
        SPDLOG_LOGGER_ERROR(logger, "Executor failed: {}. New requests will be rejected.", reason);
    }
    flushExecutorLogs(logger);
    if (transitioned) {
        state.notifyFailed();
    }
}

}  // namespace ovms
