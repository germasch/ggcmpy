#pragma once

#include <openggcm/tracing/particle.hxx>
#include <openggcm/util.hxx>

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

namespace openggcm
{
namespace tracing
{

// An event stops a particle at the first position where it returns anything
// with info set (any state but VALID), and that value becomes the particle's
// state. Positions are in the units of the particle positions (not scaled by
// scale_r).
//
// Events are owned by value through clone(), so a list of events does not
// depend on the lifetime of the objects it was built from.
class event
{
public:
  virtual ~event() = default;
  virtual state_type operator()(double t, const double3 &r) const = 0;
  virtual std::unique_ptr<event> clone() const = 0;
};

// OUT_OF_BOUNDS when r is outside the box [lower, upper] (inclusive).
class box_event : public event
{
public:
  box_event(const double3 &lower, const double3 &upper)
      : lower_(lower), upper_(upper)
  {
  }

  state_type operator()(double, const double3 &r) const override
  {
    for (std::size_t i = 0; i < 3; ++i)
    {
      if (!(lower_[i] <= r[i] && r[i] <= upper_[i]))
      {
        return state_type::OUT_OF_BOUNDS;
      }
    }
    return state_type::VALID;
  }

  std::unique_ptr<event> clone() const override
  {
    return std::make_unique<box_event>(*this);
  }

private:
  double3 lower_, upper_;
};

// INSIDE_RADIUS when |r| < radius.
class radius_event : public event
{
public:
  explicit radius_event(double radius) : radius_(radius) {}

  state_type operator()(double, const double3 &r) const override
  {
    return std::sqrt(norm2(r)) >= radius_ ? state_type::VALID
                                          : state_type::INSIDE_RADIUS;
  }

  std::unique_ptr<event> clone() const override
  {
    return std::make_unique<radius_event>(*this);
  }

private:
  double radius_;
};

// State of the first event that stops a particle at (t, r), else VALID.
inline state_type first_event(const std::vector<std::unique_ptr<event>> &events,
                              double t, const double3 &r)
{
  for (const auto &ev : events)
  {
    state_type code = (*ev)(t, r);
    if (!is_valid(code))
    {
      return code;
    }
  }
  return state_type::VALID;
}

} // namespace tracing
} // namespace openggcm
