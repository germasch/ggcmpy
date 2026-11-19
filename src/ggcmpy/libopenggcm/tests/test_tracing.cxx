#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include <openggcm/emfields.hxx>
#include <openggcm/tracing/boris.hxx>
#include <openggcm/tracing/events.hxx>
#include <openggcm/tracing/particle.hxx>

using namespace openggcm;

namespace
{

// Uniform B along z, NaN for x > 1, as fields are outside their grid.
class wall_fields : public emfields
{
public:
  double3 E(double t, double3 r) const override
  {
    return r[0] > 1.0 ? nan3() : double3{0.0, 0.0, 0.0};
  }

  double3 B(double t, double3 r) const override
  {
    return r[0] > 1.0 ? nan3() : double3{0.0, 0.0, 1.0e-6};
  }

  std::string repr() const override { return "wall_fields()"; }

private:
  static double3 nan3()
  {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan, nan};
  }
};

} // namespace

TEST(tracing, boris_stops_at_nan_field)
{
  wall_fields fields;
  tracing::boris pusher(fields, 1.0, 1.0);

  tracing::particles prts;
  prts.push_back(0, 0.0, {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0});

  // Without the finiteness check this loop would never end: time becomes NaN
  // and t_final is never reached.
  pusher.push(prts, 1e6, 1000, 1e-3, 0.1, std::nullopt, false);

  EXPECT_LT(prts.t(0), 1e6);
  EXPECT_TRUE(std::isfinite(prts.r(0)[0]));
  EXPECT_LE(prts.r(0)[0], 1.0);
  EXPECT_EQ(prts.state(0), tracing::state_type::FIELD_INVALID);
}

TEST(tracing, box_event)
{
  tracing::box_event box(double3{-1.0, -1.0, -1.0}, double3{1.0, 1.0, 1.0});

  EXPECT_EQ(box(0.0, double3{0.0, 0.0, 0.0}), tracing::state_type::VALID);
  // the box is inclusive at its edges
  EXPECT_EQ(box(0.0, double3{1.0, -1.0, 1.0}), tracing::state_type::VALID);
  EXPECT_EQ(box(0.0, double3{1.5, 0.0, 0.0}),
            tracing::state_type::OUT_OF_BOUNDS);
}

TEST(tracing, radius_event)
{
  tracing::radius_event radius(2.0);

  EXPECT_EQ(radius(0.0, double3{3.0, 0.0, 0.0}), tracing::state_type::VALID);
  EXPECT_EQ(radius(0.0, double3{0.0, 1.0, 0.0}),
            tracing::state_type::INSIDE_RADIUS);
}
