#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include <openggcm/emfields.hxx>
#include <openggcm/tracing/boris.hxx>
#include <openggcm/tracing/events.hxx>
#include <openggcm/tracing/guiding_center.hxx>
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

// Dipole B, uniform E, in SI units
class dipole_with_E : public emfields_dipole
{
public:
  dipole_with_E() : emfields_dipole(double3{0.0, 0.0, -8.0e22}) {}

  double3 E(double t, double3 r) const override { return {2e-2, -1e-2, 5e-3}; }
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

TEST(tracing, from_guiding_center_inverts_to_guiding_center)
{
  dipole_with_E fields;
  const double R_E = 6.371e6;
  tracing::guiding_center conv(fields, -constants::e, constants::m_e);

  tracing::particles prts;
  prts.push_back(0, 0.0, {5.0 * R_E, 0.0, 0.0}, {0.0, 0.5, 0.4});
  prts.push_back(1, 1.0, {-4.0 * R_E, 2.0 * R_E, 1.0 * R_E}, {0.1, -0.3, 0.6},
                 tracing::state_type::SNAPSHOT_EQUATOR);

  auto gcs = conv.to_guiding_center(prts);
  ASSERT_EQ(gcs.size(), 2u);
  for (std::size_t n = 0; n < gcs.size(); ++n)
  {
    EXPECT_TRUE(tracing::is_gca(gcs.state(n)));
    EXPECT_GT(gcs.u(n)[1], 0.0); // mu
    EXPECT_LE(std::abs(gcs.u(n)[2]), constants::pi);
  }
  // the info of the state is kept
  EXPECT_EQ(tracing::without_gca(gcs.state(1)),
            tracing::state_type::SNAPSHOT_EQUATOR);

  auto back = conv.from_guiding_center(gcs);
  for (std::size_t n = 0; n < prts.size(); ++n)
  {
    EXPECT_FALSE(tracing::is_gca(back.state(n)));
    EXPECT_EQ(back.state(n), prts.state(n));
    EXPECT_NEAR(norm(back.r(n) - prts.r(n)), 0.0, 1e-6);
    EXPECT_NEAR(norm(back.u(n) - prts.u(n)), 0.0, 1e-12);
  }

  // rows of the wrong kind are rejected
  EXPECT_THROW(conv.to_guiding_center(gcs), std::invalid_argument);
  EXPECT_THROW(conv.from_guiding_center(prts), std::invalid_argument);
}

TEST(tracing, gyro_basis_is_right_handed_and_not_defined_along_x)
{
  auto [e1, e2] = tracing::gyro_basis({0.0, 0.0, 1.0});
  EXPECT_NEAR(norm(e1 - double3{0.0, 1.0, 0.0}), 0.0, 1e-15);
  EXPECT_NEAR(norm(e2 - double3{-1.0, 0.0, 0.0}), 0.0, 1e-15);
  EXPECT_THROW(tracing::gyro_basis({1.0, 0.0, 0.0}), std::invalid_argument);
}
