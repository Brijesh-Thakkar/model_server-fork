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
#include <functional>
#include <memory>
#include <string>

#include <gtest/gtest.h>

#include "src/mediapipe_internal/mediapipegraphconfig.hpp"
#include "src/mediapipe_internal/mediapipegraphdefinition.hpp"
#include "src/mediapipe_internal/pipelinedefinitionstatus.hpp"
#include "src/servable_definition_unload_guard.hpp"
#include "src/status.hpp"
#include "constructor_enabled_model_manager.hpp"
#include "test_utils.hpp"

using namespace ovms;

namespace {
const std::string simplePbtxt = R"(
    input_stream: "in"
    output_stream: "out"
)";

class DefinitionWithSidePackets : public DummyMediapipeGraphDefinition {
public:
    using DummyMediapipeGraphDefinition::DummyMediapipeGraphDefinition;
    std::function<void(const std::string&)> failureCallback() const { return sidePacketMaps->executorFailureCallback; }
};

class DefinitionFailingDuringValidation : public DummyMediapipeGraphDefinition {
public:
    using DummyMediapipeGraphDefinition::DummyMediapipeGraphDefinition;
    Status validateForConfigFileExistence() override {
        onServableExecutorFailed("failed during validation");
        return DummyMediapipeGraphDefinition::validateForConfigFileExistence();
    }
};
}  // namespace

class MediapipeExecutorFailureTest : public ::testing::Test {
protected:
    ConstructorEnabledModelManager manager;
    MediapipeGraphConfig config{"graph1", "", ""};

    std::unique_ptr<DefinitionWithSidePackets> makeValidatedDefinition() {
        auto definition = std::make_unique<DefinitionWithSidePackets>("graph1", config, simplePbtxt, nullptr);
        EXPECT_EQ(definition->validate(manager), StatusCode::OK);
        EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::AVAILABLE);
        return definition;
    }
};

TEST_F(MediapipeExecutorFailureTest, ExecutorFailureMakesGraphNotAvailable) {
    auto definition = makeValidatedDefinition();
    definition->onServableExecutorFailed("step failed");
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::EXECUTOR_FAILED);
    EXPECT_FALSE(definition->isAvailable());
    EXPECT_FALSE(definition->getStatus().appearsAvailable());
}

TEST_F(MediapipeExecutorFailureTest, RequestsToFailedGraphAreRejectedAsExecutorFailed) {
    auto definition = makeValidatedDefinition();
    definition->onServableExecutorFailed("step failed");
    std::unique_ptr<ServableDefinitionUnloadGuard> guard;
    EXPECT_EQ(definition->waitForLoaded(guard, 0), StatusCode::LLM_EXECUTOR_FAILED);
}

TEST_F(MediapipeExecutorFailureTest, FailedGraphRequiresReloadEvenWithUnchangedConfig) {
    auto definition = makeValidatedDefinition();
    EXPECT_FALSE(definition->isReloadRequired(config));
    definition->onServableExecutorFailed("step failed");
    EXPECT_TRUE(definition->isReloadRequired(config));
}

TEST_F(MediapipeExecutorFailureTest, ReloadMakesFailedGraphAvailableAgain) {
    auto definition = makeValidatedDefinition();
    definition->onServableExecutorFailed("step failed");
    ASSERT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::EXECUTOR_FAILED);

    ASSERT_EQ(definition->reload(manager, config), StatusCode::OK);
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::AVAILABLE);
    EXPECT_TRUE(definition->isAvailable());
    std::unique_ptr<ServableDefinitionUnloadGuard> guard;
    EXPECT_EQ(definition->waitForLoaded(guard, 0), StatusCode::OK);
}

TEST_F(MediapipeExecutorFailureTest, CallbackRegisteredForServablesMarksGraphFailed) {
    auto definition = makeValidatedDefinition();
    auto callback = definition->failureCallback();
    ASSERT_TRUE(callback);
    callback("step failed");
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::EXECUTOR_FAILED);
}

TEST_F(MediapipeExecutorFailureTest, CallbackDoesNotKeepDefinitionAliveAndIsSafeAfterItIsDestroyed) {
    std::function<void(const std::string&)> callback;
    {
        auto definition = makeValidatedDefinition();
        callback = definition->failureCallback();
        ASSERT_TRUE(callback);
    }
    EXPECT_NO_THROW(callback("step failed"));
}

TEST_F(MediapipeExecutorFailureTest, FailureOfRetiredGraphIsIgnored) {
    auto definition = makeValidatedDefinition();
    definition->retire();
    definition->onServableExecutorFailed("step failed");
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::RETIRED);
}

TEST_F(MediapipeExecutorFailureTest, FailureBeforeGraphIsAvailableEndsInExecutorFailed) {
    DefinitionFailingDuringValidation definition("graph1", config, simplePbtxt, nullptr);
    ASSERT_EQ(definition.validate(manager), StatusCode::OK);
    EXPECT_EQ(definition.getStateCode(), PipelineDefinitionStateCode::EXECUTOR_FAILED);
    EXPECT_FALSE(definition.isAvailable());
}

TEST_F(MediapipeExecutorFailureTest, FailureWhileGraphIsReloadingIsAppliedWhenItBecomesAvailable) {
    auto definition = makeValidatedDefinition();
    definition->forceReloadEventForTest();
    ASSERT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::RELOADING);

    definition->onServableExecutorFailed("step failed");
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::RELOADING);

    definition->forceValidationPassedEventForTest();
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::EXECUTOR_FAILED);
}

TEST_F(MediapipeExecutorFailureTest, FailureOfServablesFromPreviousLoadIsIgnored) {
    auto definition = makeValidatedDefinition();
    auto oldCallback = definition->failureCallback();
    ASSERT_EQ(definition->reload(manager, config), StatusCode::OK);
    ASSERT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::AVAILABLE);

    oldCallback("step failed");
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::AVAILABLE);

    definition->failureCallback()("step failed");
    EXPECT_EQ(definition->getStateCode(), PipelineDefinitionStateCode::EXECUTOR_FAILED);
}
