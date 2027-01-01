#pragma once

#include <vector>

class Robot;

enum class eActionMode
{
    DirectMotor,    // SetMotor() in [-1, 1]
    ServoTarget,    // SetJointTarget(): 0 = rest pose, -1 and 1 = limits of the joint.
                    // Joint without limits (wheel): SetJointSpeed(), -1 and 1 = -/+ max_joint_speed
                    // (0 and max_joint_speed if allow_reverse = 0)
    Actuator        // All the actuators, [-1, 1] mapped on their ctrlrange (thrusters...)
};

class Action
{
public:
    explicit Action(int size, eActionMode mode = eActionMode::ServoTarget);    // size: one value per joint or actuator

    int Size() const { return static_cast<int>(mValues.size()); }
    eActionMode Mode() const { return mMode; }

    void Reset();
    void SetValues(const float* values, int count);
    void SetValues(const std::vector<float>& values);

    const std::vector<float>& Values() const { return mValues; }
    float* Data() { return mValues.data(); }
    const float* Data() const { return mValues.data(); }

    void Apply(Robot& robot) const;

private:
    eActionMode mMode = eActionMode::ServoTarget;
    std::vector<float> mValues;
};