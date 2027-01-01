/* SimWalk by Edouard Halbert
This work is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License
http://creativecommons.org/licenses/by-nc-nd/4.0/ */

// Generic task: episodes, goal, obstacles and scene objects. Shared by the training and the viewer so that
// both run the policy at the same rate, with the same observation and actions.

#pragma once

#include "Action.h"
#include "ModelConfig.h"
#include "Robot.h"

#include <random>
#include <string>
#include <vector>

class Environment
{
public:
    struct sResult
    {
        float reward = 0.0f;
        bool  terminated = false;   // Failed
        bool  truncated = false;    // Time limit
        bool  reached = false;      // Goal reached, a new one has been placed
        bool  hit = false;          // Body touching an obstacle
    };

    // The robot must be loaded. Throws if the configuration does not fit the model.
    explicit Environment(Robot& robot);

    int ObsSize() const { return static_cast<int>(mObservation.size()); }
    int ActSize() const { return mAction.Size(); }
    double ActionDuration() const;              // Seconds of simulation per action
    int MaxSteps() const { return mConfig.episodeSteps; }
    PPO::sNetwork Network() const;      // Sizes of the policy of this task
    std::string UnsupportedNetworkMessage() const;

    // Training only: new masses and friction at each Reset(rng)
    void SetDynamicsRandomization(bool enabled) { mRandomizeDynamics = enabled; }

    // Shortens the current episode only, to desynchronize the training threads
    void SetTimeOffset(int steps) { mTimeOffset = steps; }

    void Seed(uint32_t seed) { mTargetRng.seed(seed); }     // Sequence of goals
    void NewTarget();                                       // Places another goal
    void SetStop(bool stop);                                // Viewer: asks the robot to stand still

    // Flight cycle of the models with "landing = 1"
    enum class eFlightPhase { Takeoff, Cruise, Descent, Landed };
    eFlightPhase FlightPhase() const { return mPhase; }
    void Reset(std::mt19937* rng = nullptr);                // nullptr: exact initial pose

    const float* Obs() const { return mObservation.data(); }
    int StepCount() const { return mStepCount; }

    bool NeedsAction() const { return mSubstep == 0; }
    void SetAction(const float* action);                    // Clamped to [-1, 1]
    bool Substep(bool updateGeometry = true);               // True when the action is complete
    sResult Evaluate();                                     // Once after Substep() returned true
    sResult Step(const float* action);                      // Complete action: used by the training

    // Sum of each reward term since the last clear, in the order of Config().rewards
    const std::vector<float>& TermSums() const { return mTermSums; }
    void ClearTermSums() { mTermSums.assign(mConfig.rewards.size(), 0.0f); }

private:
    bool Stopped() const { return mStopRequested || mStopSteps > 0; }
    void ScheduleStop();                        // Training: random periods of standing still
    glm::vec3 Goal() const
    {
        // Stop order: the goal is where the robot is, so the policy observes a null direction
        if (Stopped())
            return mRobot.GetRootState().position;
        if (mConfig.landing)
            return mAim;            // Intermediate point followed by the policy
        return glm::vec3(mTarget, mRobot.HasWater() ? mTargetDepth
            : mConfig.goalHeight + mRobot.GroundHeight(mTarget));
    }
    void PlaceTarget();
    void StartTakeoff();                        // New flight from the current position
    void UpdateFlight(sResult& result);         // Once per action
    float HeightAboveGround() const;
    float DistanceLeft(const glm::vec3& position) const;    // To the objective of the current phase
    void PlaceTargetInWater();
    bool NearObstacle(const glm::vec2& point) const;
    void PlaceObstacles(std::mt19937& rng);
    void PlaceProps(std::mt19937& rng);
    void Observe();

    Robot&              mRobot;
    const sModelConfig& mConfig;
    Action              mAction;
    std::vector<float>  mPrevAction;
    std::vector<float>  mObservation;
    std::mt19937        mTargetRng{ 1 };
    glm::vec2           mTarget{ 0.0f };
    float               mTargetDepth = 0.0f;    // z of the goal, in water only
    glm::vec2           mObstacles[Robot::kObstacleCount] = {};
    bool                mRandomizeDynamics = false;
    int                 mStepCount = 0;
    int                 mSubstep = 0;
    int                 mTimeOffset = 0;
    bool                mStopRequested = false; // From the viewer
    int                 mStopSteps = 0;         // Training: actions left in the current stop
    std::vector<float>  mTermSums;

    // Landing task
    Action              mIdle;                  // Command sent while landed: motors off
    eFlightPhase        mPhase = eFlightPhase::Takeoff;
    glm::vec3           mAim{ 0.0f };
    glm::vec2           mTakeoff{ 0.0f };       // Where the current flight started
    int                 mPhaseSteps = 0;        // Actions spent landed, or settling before that
    bool                mOnGround = false;
    bool                mCrashed = false;
    glm::vec3           mPrevPosition{ 0.0f };  // Root position before the action
};
