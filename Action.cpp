#include "Action.h"
#include "Robot.h"

#include <algorithm>

Action::Action(int size, eActionMode mode)
    : mMode(mode)
    , mValues(size, 0.0f)
{
}

void Action::Reset()
{
    std::fill(mValues.begin(), mValues.end(), 0.0f);
}

void Action::SetValues(const float* values, int count)
{
    if (!values)
        return;
    const int n = std::min(Size(), count);
    for (int i = 0; i < n; ++i)
        mValues[i] = std::clamp(values[i], -1.0f, 1.0f);
}

void Action::SetValues(const std::vector<float>& values)
{
    SetValues(values.data(), static_cast<int>(values.size()));
}

void Action::Apply(Robot& robot) const
{
    
    const int count = mMode == eActionMode::Actuator ? robot.GetActuatorCount() : robot.GetJointCount();
    const int n = std::min(Size(), count);
    // Common wheel command: mean of the actions of all the wheels
    float wheelMean = 0.0f;
    int wheels = 0;
    if (mMode == eActionMode::ServoTarget)
    {
        for (int i = 0; i < n; ++i)
        {
            if (robot.IsContinuousJoint(i))
            {
                wheelMean += mValues[i];
                ++wheels;
            }
        }
        if (wheels > 0)
            wheelMean /= wheels;
    }
    for (int i = 0; i < n; ++i)
    {
        if (mMode == eActionMode::Actuator)
        {
            robot.SetActuator(i, mValues[i]);
        }
        else if (mMode == eActionMode::DirectMotor)
        {
            robot.SetMotor(i, mValues[i]);
        }
        else if (robot.IsContinuousJoint(i))
        {
            // A wheel: the action is its speed. With reverse: 0 = stopped. Without: -1 = stopped
            const sModelConfig& config = robot.Config();
            const float value = config.sameWheelSpeed ? wheelMean : mValues[i];
            const float ratio = config.allowReverse ? value : 0.5f * (value + 1.0f);
            robot.SetJointSpeed(i, ratio * config.maxJointSpeed);
        }
        else
        {
            const glm::vec2 range = robot.GetJointRange(i);
            float targetAngle;
            if (robot.HasRestPose())
            {
                // Piecewise linear, so that action 0 is the rest pose
                const float rest = robot.GetRestAngle(i);
                const float a = mValues[i];
                targetAngle = rest + a * (a > 0.0f ? range.y - rest : rest - range.x);
            }
            else
            {
                const float alpha = 0.5f * (mValues[i] + 1.0f);
                targetAngle = range.x + alpha * (range.y - range.x);
            }
            robot.SetJointTarget(i, targetAngle);
        }
    }
}