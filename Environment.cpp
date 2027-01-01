/* SimWalk by Edouard Halbert
This work is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License
http://creativecommons.org/licenses/by-nc-nd/4.0/ */

#include "Environment.h"
#include "Observation.h"
#include "Reward.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace
{
    constexpr float kObstacleHalfSize = SimConfig::kObstacleHalfSize;
    constexpr float kObstacleMinDist = 1.5f;     // Obstacles are placed around the start (m)
    constexpr float kObstacleMaxDist = 6.0f;
    constexpr float kObstacleSpacing = 0.8f;     // Minimum distance between two obstacles (m)
    constexpr float kTwoPi = 6.2831853f;
    constexpr float kPropStartClearance = 1.0f;  // Free distance between the start and a scene object (m)
    constexpr float kPropRange = 5.0f;           // Spread of the objects beyond that distance (m)

    // Landing task
    constexpr float kGroundMargin = 0.02f;       // On the ground below landing_height + this (m)
    constexpr float kTakeoffDone = 0.8f;         // Share of the cruise altitude which ends the takeoff
    constexpr float kRestSpeed = 0.2f;           // Landed: slower than this (m/s)
    constexpr float kRestUpright = 0.95f;        // and level (cosine of the tilt)
    constexpr float kSettleTime = 0.2f;          // for this long (s)
    constexpr float kGroundTime = 1.0f;          // Pause on the target before the next flight (s)
    constexpr float kGroundPenalty = 1.5f;       // Per action on the ground between two pads

    bool Contains(const std::vector<std::string>& list, const char* name)
    {
        return std::find(list.begin(), list.end(), name) != list.end();
    }
}

Environment::Environment(Robot& robot)
    : mRobot(robot)
    , mConfig(robot.Config())
    , mAction(mConfig.action == eActionMode::Actuator ? robot.GetActuatorCount() : robot.GetJointCount(), mConfig.action)
    , mPrevAction(mAction.Size(), 0.0f)
    , mIdle(mAction.Size(), mConfig.action)
{
    // Motors off: -1 is no thrust for an actuator, 0 is the rest pose for a servo
    mIdle.SetValues(std::vector<float>(mAction.Size(), mConfig.action == eActionMode::Actuator ? -1.0f : 0.0f));

    if (mAction.Size() == 0)
        throw std::runtime_error("Nothing to control: check \"action\" and the actuators of the model");

    bool needsFeet = Contains(mConfig.observations, "foot_contacts");
    for (const sRewardTerm& term : mConfig.rewards)
        needsFeet = needsFeet || term.name == "gait" || term.name == "foot_clearance"
            || term.name == "hop" || term.name == "feet_offset";
    if (needsFeet && mRobot.GetFootCount() == 0)
        throw std::runtime_error("\"legs\" is required by foot_contacts, gait and foot_clearance");

    mRobot.SetTargetRadius(mConfig.goalRadius);     // The marker shows the "goal reached" area
    mRobot.kp = mConfig.kp;
    mRobot.kd = mConfig.kd;

    // Gain of a joint: the last prefix of the list which matches its name, -1 if none
    const auto gainOf = [](const std::vector<std::pair<std::string, float>>& gains, const std::string& joint)
    {
        float value = -1.0f;
        for (const auto& [prefix, gain] : gains)
        {
            if (joint.rfind(prefix, 0) == 0)
                value = gain;
        }
        return value;
    };
    for (const auto* gains : { &mConfig.jointKp, &mConfig.jointKd })
    {
        for (const auto& [prefix, gain] : *gains)
        {
            bool found = false;
            for (int i = 0; i < mRobot.GetJointCount(); ++i)
                found = found || mRobot.GetJointName(i).rfind(prefix, 0) == 0;
            if (!found)
                throw std::runtime_error("No joint starting with \"" + prefix + "\"");
        }
    }
    for (int i = 0; i < mRobot.GetJointCount(); ++i)
    {
        const std::string name = mRobot.GetJointName(i);
        mRobot.SetJointGains(i, gainOf(mConfig.jointKp, name), gainOf(mConfig.jointKd, name));
    }
    std::fill(std::begin(mObstacles), std::end(mObstacles), glm::vec2(1e6f));
    ClearTermSums();
    Observe();      // Gives the size of the observation
}

double Environment::ActionDuration() const { return mConfig.frameSkip * mRobot.GetTimestep(); }

PPO::sNetwork Environment::Network() const
{
    return { ObsSize(), ActSize(), mConfig.hiddenSize, mConfig.numLayers };
}

std::string Environment::UnsupportedNetworkMessage() const
{
    return "Network not compiled: add X(" + std::to_string(ObsSize()) + ", " + std::to_string(ActSize()) + ", "
        + std::to_string(mConfig.hiddenSize) + ", " + std::to_string(mConfig.numLayers) + ") to NetworkList.h";
}

void Environment::NewTarget()
{
    PlaceTarget();
    StartTakeoff();
    Observe();
}

void Environment::Reset(std::mt19937* rng)
{
    if (rng && mRandomizeDynamics)
        mRobot.RandomizeDynamics(*rng, mConfig.massRandomization, mConfig.frictionMin, mConfig.frictionMax);
    mRobot.Reset();
    if (rng)
        mRobot.Randomize(*rng, mConfig.jointNoise, mConfig.yawNoise, mConfig.positionNoise, mConfig.velocityNoise);
    // Training in water: any starting depth, so that the policy learns to go down as well as up.
    // The viewer and the evaluation start on the bottom.
    if (rng && mRobot.HasWater())
    {
        std::uniform_real_distribution<float> height(mRobot.GetRootState().position.z, mRobot.GetWaterMax().z - 0.3f);
        mRobot.SetRootHeight(height(*rng));
    }
    // Training: new layout each episode. Viewer: a fixed layout per session.
    if (mConfig.obstacles)
        PlaceObstacles(rng ? *rng : mTargetRng);
    PlaceProps(rng ? *rng : mTargetRng);    // Draws nothing without an enabled object
    mAction.Reset();
    std::fill(mPrevAction.begin(), mPrevAction.end(), 0.0f);
    mStepCount = 0;
    mTimeOffset = 0;
    mSubstep = 0;
    mStopSteps = 0;
    PlaceTarget();
    mCrashed = false;
    mOnGround = HeightAboveGround() < mConfig.landingHeight + kGroundMargin;
    StartTakeoff();
    Observe();
}

float Environment::HeightAboveGround() const
{
    const glm::vec3 position = mRobot.GetRootState().position;
    return position.z - mRobot.GroundHeight(glm::vec2(position));
}

void Environment::StartTakeoff()
{
    mPhase = eFlightPhase::Takeoff;
    mPhaseSteps = 0;
    mTakeoff = glm::vec2(mRobot.GetRootState().position);
    mAim = glm::vec3(mTakeoff, mRobot.GroundHeight(mTakeoff) + mConfig.goalHeight);

    // A model which jumps cannot climb on the spot: it heads for the goal at once
    if (mConfig.launchForward > 0.0f)
    {
        mPhase = eFlightPhase::Cruise;
        mAim = glm::vec3(mTarget, mRobot.GroundHeight(mTarget) + mConfig.goalHeight);
    }
}

// Distance still to cover in the current phase. The progress reward is its decrease during one
// action, measured with the same phase before and after: a change of phase never costs anything.
float Environment::DistanceLeft(const glm::vec3& position) const
{
    const float ground = mRobot.GroundHeight(mTarget);
    const float cruise = ground + mConfig.goalHeight;

    if (mPhase == eFlightPhase::Takeoff)
        return std::fabs(mRobot.GroundHeight(mTakeoff) + mConfig.goalHeight - position.z);
    if (mPhase == eFlightPhase::Cruise)
        return glm::length(glm::vec3(mTarget, cruise) - position);
    return glm::length(glm::vec3(mTarget, ground + mConfig.landingHeight) - position);
}

// Takeoff -> cruise -> descent -> landed, then a new target and a new takeoff.
// The policy only follows mAim: its observations do not change.
void Environment::UpdateFlight(sResult& result)
{
    const sRootState root = mRobot.GetRootState();
    const float ground = mRobot.GroundHeight(mTarget);
    const float cruise = ground + mConfig.goalHeight;
    const float away = glm::length(mTarget - glm::vec2(root.position));
    const float duration = static_cast<float>(ActionDuration());

    switch (mPhase)
    {
    case eFlightPhase::Takeoff:
        if (HeightAboveGround() > kTakeoffDone * mConfig.goalHeight)
        {
            mPhase = eFlightPhase::Cruise;
            mAim = glm::vec3(mTarget, cruise);
        }
        break;

    case eFlightPhase::Cruise:
        if (away < std::max(mConfig.approachDistance, mConfig.goalRadius))
            mPhase = eFlightPhase::Descent;
        break;

    case eFlightPhase::Descent:
    {
        const float pad = ground + mConfig.landingHeight;
        if (mConfig.approachDistance > mConfig.goalRadius)
        {
            // Slope: the aimed height follows the distance still to cover, and never rises again
            const float share = std::clamp((away - mConfig.goalRadius)
                / (mConfig.approachDistance - mConfig.goalRadius), 0.0f, 1.0f);
            mAim.z = std::min(mAim.z, pad + share * (cruise - pad));
        }
        else if (away < 2.0f * mConfig.goalRadius)  // Goes down only above the target
            mAim.z = std::max(mAim.z - mConfig.descentSpeed * duration, pad);

        const bool resting = mOnGround && away < mConfig.goalRadius
            && glm::length(root.linearVelocity) < kRestSpeed && root.rotation[2][2] > kRestUpright;
        mPhaseSteps = resting ? mPhaseSteps + 1 : 0;
        if (mPhaseSteps * duration >= kSettleTime)
        {
            mPhase = eFlightPhase::Landed;
            mPhaseSteps = 0;
            result.reached = true;
            result.reward += mConfig.goalBonus;
        }
        break;
    }

    case eFlightPhase::Landed:
        if (++mPhaseSteps * duration >= kGroundTime)
        {
            PlaceTarget();
            if (mConfig.launchForward > 0.0f)
            {
                const glm::vec2 way = mTarget - glm::vec2(root.position);
                mRobot.Launch(std::atan2(way.y, way.x), mConfig.launchForward, mConfig.launchUp);
            }
            StartTakeoff();
        }
        break;
    }
}

void Environment::SetStop(bool stop)
{
    if (stop == mStopRequested)
        return;
    mStopRequested = stop;
    Observe();
}

void Environment::ScheduleStop()
{
    constexpr int kMinSteps = 100, kMaxSteps = 250;     // 2 to 5 s at 50 Hz

    if (mStopSteps > 0)
    {
        if (--mStopSteps == 0)
            Observe();                                  // The goal is visible again
        return;
    }
    const float share = std::min(mConfig.stopFraction, 0.9f);
    if (share <= 0.0f)
        return;                                         // Draws nothing: same goals as before

    // A stop can begin at any time, in the middle of a stride as well
    const float probability = share / ((1.0f - share) * 0.5f * (kMinSteps + kMaxSteps));
    if (std::uniform_real_distribution<float>(0.0f, 1.0f)(mTargetRng) < probability)
    {
        mStopSteps = std::uniform_int_distribution<int>(kMinSteps, kMaxSteps)(mTargetRng);
        Observe();
    }
}

void Environment::SetAction(const float* action)
{
    mPrevAction = mAction.Values();
    mPrevPosition = mRobot.GetRootState().position;
    mAction.SetValues(action, mAction.Size());
    // Landed on the target: the motors are off whatever the policy says
    if (mConfig.landing && mPhase == eFlightPhase::Landed)
        mIdle.Apply(mRobot);
    else
        mAction.Apply(mRobot);
}

bool Environment::Substep(bool updateGeometry)
{
    const glm::vec3 velocity = mRobot.GetRootState().linearVelocity;           // Before the impact
    mRobot.Step(updateGeometry);
    if (mConfig.landing)
    {
        const bool onGround = HeightAboveGround() < mConfig.landingHeight + kGroundMargin;
        const bool hard = std::fabs(velocity.z) > mConfig.crashSpeed
            || glm::length(glm::vec2(velocity)) > mConfig.crashSlide;
        mCrashed = mCrashed || (onGround && !mOnGround && hard);
        mOnGround = onGround;
    }
    if (++mSubstep < mConfig.frameSkip)
        return false;
    mSubstep = 0;
    ++mStepCount;
    Observe();
    return true;
}

Environment::sResult Environment::Evaluate()
{
    const sRootState root = mRobot.GetRootState();
    const float upZ = root.rotation[2][2];          // Cosine of the tilt angle
    const glm::vec3 goal = Goal();
    const float clock = kTwoPi * mConfig.gaitFrequency * mStepCount * mConfig.frameSkip
                      * static_cast<float>(mRobot.GetTimestep());

    sResult result;
    result.reward = ComputeReward({ mConfig, mRobot, goal, mAction.Values(), mPrevAction, clock, Stopped() }, mTermSums.data());
    result.hit = mConfig.obstacles && mRobot.CountBodyObstacleContacts() > 0;

    const float height = root.position.z - mRobot.GroundHeight(glm::vec2(root.position));

    // Negated tests so that a diverged simulation (NaN) also ends the episode.
    // With landing, touching the ground is allowed: only a hard impact is a crash.
    const bool tooLow = mConfig.landing ? mCrashed || !std::isfinite(height) : !(height > mConfig.minHeight);
    const float remaining = mConfig.landing ? glm::length(mTarget - glm::vec2(root.position))
        : glm::length(goal - root.position);
    result.terminated = !(upZ > mConfig.minUpright) || tooLow
        || (mConfig.maxGoalDistance > 0.0f && !(remaining < mConfig.maxGoalDistance));
    result.truncated = !result.terminated && mStepCount + mTimeOffset >= mConfig.episodeSteps;

    // The episode goes on with a new goal
    // In water the goal is a point in 3D, on the ground it is a disc
    const float distance = mRobot.HasWater() ? glm::length(goal - root.position)
        : glm::length(mTarget - glm::vec2(root.position));
    if (mConfig.landing)
    {
        if (mCrashed)
            result.reward -= mConfig.crashPenalty * mConfig.rewardScale;
        if (!result.terminated && !Stopped())
        {
            // Touching the ground away from both the departure and the target pads: hopping
            const bool hopping = mOnGround && mPhase != eFlightPhase::Landed
                && remaining > mConfig.goalRadius
                && glm::length(glm::vec2(root.position) - mTakeoff) > mConfig.goalRadius;
            if (hopping)
                result.reward -= kGroundPenalty * mConfig.rewardScale;

            // Speed towards the objective, capped so that diving on the target does not pay
            if (mPhase != eFlightPhase::Landed)
            {
                float speed = (DistanceLeft(mPrevPosition) - DistanceLeft(root.position))
                    / static_cast<float>(ActionDuration());
                if (hopping)
                    speed = std::min(speed, 0.0f);      // Progress made on the ground does not pay
                const bool vertical = mPhase == eFlightPhase::Descent && mConfig.approachDistance <= mConfig.goalRadius;
                const float cap = vertical ? mConfig.descentSpeed : mConfig.targetSpeed;
                result.reward += mConfig.progressReward * std::min(speed, cap) * mConfig.rewardScale;
            }
            UpdateFlight(result);
            Observe();
        }
    }
    else if (!result.terminated && !Stopped() && distance < mConfig.goalRadius)
    {
        result.reached = true;
        result.reward += mConfig.goalBonus;
        PlaceTarget();
        Observe();
    }
    return result;
}

Environment::sResult Environment::Step(const float* action)
{
    SetAction(action);
    while (!Substep(false)) {}
    const sResult result = Evaluate();
    if (!result.terminated)
        ScheduleStop();
    return result;
}

// Random position around the robot, in any direction, inside the arena
void Environment::PlaceTarget()
{
    if (mRobot.HasWater())
    {
        PlaceTargetInWater();
        return;
    }

    std::uniform_real_distribution<float> angle(-3.14159265f, 3.14159265f);
    std::uniform_real_distribution<float> radius(mConfig.goalMinDist, mConfig.goalMaxDist);
    const glm::vec2 position(mRobot.GetRootState().position);
    const float arena = mConfig.arenaHalfSize;

    for (int attempt = 0; attempt < 32; ++attempt)
    {
        const float a = angle(mTargetRng);
        mTarget = position + radius(mTargetRng) * glm::vec2(std::cos(a), std::sin(a));
        if (std::fabs(mTarget.x) <= arena && std::fabs(mTarget.y) <= arena && !NearObstacle(mTarget))
            break;
    }
    mTarget = glm::clamp(mTarget, glm::vec2(-arena), glm::vec2(arena));
    mRobot.SetTargetMarker(mTarget);

    // Puts some obstacles on the way to the new goal, so that the robot has to deal with them
    if (!mConfig.obstacles || mConfig.pathObstacles == 0)
        return;

    const glm::vec2 path = mTarget - position;
    const float length = glm::length(path);
    const float first = 1.5f;                   // Free distance in front of the robot (m)
    const float last = length - 1.2f;           // And before the goal
    if (last <= first)
        return;

    const glm::vec2 direction = path / length;
    const glm::vec2 side(-direction.y, direction.x);

    // The farthest obstacles are moved: none disappears right next to the robot
    int order[Robot::kObstacleCount];
    for (int i = 0; i < Robot::kObstacleCount; ++i)
        order[i] = i;
    std::sort(order, order + Robot::kObstacleCount, [&](int a, int b)
        { return glm::length(mObstacles[a] - position) > glm::length(mObstacles[b] - position); });

    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    const int count = std::min(mConfig.pathObstacles, static_cast<int>(Robot::kObstacleCount));
    for (int k = 0; k < count; ++k)
    {
        const float along = first + (k + unit(mTargetRng)) / count * (last - first);
        const float across = unit(mTargetRng) - 0.5f;
        mObstacles[order[k]] = position + along * direction + across * side;
        mRobot.SetObstacle(order[k], mObstacles[order[k]]);
    }
}

// Random point of the water volume, between goal_min_dist and goal_max_dist from the fish
void Environment::PlaceTargetInWater()
{
    // Distance kept to the walls, the bottom and the surface, so that the goal can be reached
    const glm::vec3 margin(std::max(mConfig.goalRadius, 0.3f));
    const glm::vec3 low = mRobot.GetWaterMin() + margin;
    const glm::vec3 high = mRobot.GetWaterMax() - margin;
    const glm::vec3 position = mRobot.GetRootState().position;

    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    glm::vec3 goal = 0.5f * (low + high);
    for (int attempt = 0; attempt < 64; ++attempt)
    {
        glm::vec3 point;
        for (int axis = 0; axis < 3; ++axis)
            point[axis] = low[axis] + unit(mTargetRng) * (high[axis] - low[axis]);
        goal = point;
        const float distance = glm::length(point - position);
        if (distance >= mConfig.goalMinDist && distance <= mConfig.goalMaxDist)
            break;
    }
    mTarget = glm::vec2(goal);
    mTargetDepth = goal.z;
    mRobot.SetTargetMarker(mTarget, mTargetDepth);
}

// True when a point is on an obstacle or next to it (the target marker must stay clear)
bool Environment::NearObstacle(const glm::vec2& point) const
{
    const float margin = kObstacleHalfSize + mConfig.goalRadius;
    for (int i = 0; i < Robot::kObstacleCount; ++i)
    {
        const glm::vec2 offset = glm::abs(point - mObstacles[i]);
        if (offset.x <= margin && offset.y <= margin)
            return true;
    }
    return false;
}

// Random low boxes around the start, not too close to each other
void Environment::PlaceObstacles(std::mt19937& rng)
{
    std::uniform_real_distribution<float> angle(-3.14159265f, 3.14159265f);
    std::uniform_real_distribution<float> radius(kObstacleMinDist, kObstacleMaxDist);
    const glm::vec2 origin(mRobot.GetRootState().position);

    for (int i = 0; i < Robot::kObstacleCount; ++i)
    {
        glm::vec2 position = origin;
        for (int attempt = 0; attempt < 32; ++attempt)
        {
            const float a = angle(rng);
            position = origin + radius(rng) * glm::vec2(std::cos(a), std::sin(a));

            bool clear = true;
            for (int j = 0; j < i; ++j)
                clear = clear && glm::length(position - mObstacles[j]) >= kObstacleSpacing;
            if (clear)
                break;
        }
        mObstacles[i] = position;
        mRobot.SetObstacle(i, position);
    }
}

// Stairs, ramps...: random place and heading, away from the start and from each other if possible
void Environment::PlaceProps(std::mt19937& rng)
{
    std::uniform_real_distribution<float> angle(-3.14159265f, 3.14159265f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    const glm::vec2 origin(mRobot.GetRootState().position);
    std::vector<std::pair<glm::vec2, float>> placed;    // Position, radius

    for (int i = 0; i < mRobot.GetPropCount(); ++i)
    {
        if (!mRobot.IsPropEnabled(i))
            continue;

        const float radius = mRobot.GetPropRadius(i);
        glm::vec2 position = origin;
        for (int attempt = 0; attempt < 64; ++attempt)
        {
            const float a = angle(rng);
            const float distance = radius + kPropStartClearance + kPropRange * unit(rng);
            position = origin + distance * glm::vec2(std::cos(a), std::sin(a));

            bool clear = true;
            for (const auto& [other, otherRadius] : placed)
                clear = clear && glm::length(position - other) >= radius + otherRadius;
            if (clear)
                break;
        }
        placed.emplace_back(position, radius);
        mRobot.SetProp(i, position, angle(rng));
    }
}

void Environment::Observe()
{
    const float time = mStepCount * mConfig.frameSkip * static_cast<float>(mRobot.GetTimestep());
    const glm::vec3 goal = Goal();
    ComputeObservation({ mConfig, mRobot, goal, mAction.Values(), kTwoPi * mConfig.gaitFrequency * time }, mObservation);
}
