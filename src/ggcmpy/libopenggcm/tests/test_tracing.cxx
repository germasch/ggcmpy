#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include <openggcm/emfields.hxx>
#include <openggcm/tracing/boris.hxx>
#include <openggcm/tracing/events.hxx>
#include <openggcm/tracing/gca.hxx>
#include <openggcm/tracing/guiding_center.hxx>
#include <openggcm/tracing/particle.hxx>
#include <openggcm/tracing/rk45.hxx>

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

namespace
{

using rk2 = tracing::rk45<2>;

// y'' = -y as a first order system, y = (cos t, -sin t) for y(0) = (1, 0)
rk2::vec oscillator(double, const rk2::vec &y) { return {y[1], -y[0]}; }

} // namespace

// The numbers below are from scipy.integrate.RK45 on the same problem, so the
// two take the same steps.
TEST(tracing, rk45_takes_the_steps_of_scipy)
{
  rk2 solver(oscillator, 0.0, {1.0, 0.0}, 10.0, 1e-6, {1e-9, 1e-9});

  const double t_expected[] = {0.00099900099900099922, 0.010989010989010992,
                               0.11088911088911091,    0.27397621288251806,
                               0.46878832437998152,    0.68516551351112498};
  const double y0_expected[] = {0.99999950099854351, 0.99993962142634663,
                                0.9938580997401778,  0.96270269390762975,
                                0.8921163641673906,  0.77431427350457938};
  int n = 0;
  while (solver.status() == rk2::status_type::running)
  {
    ASSERT_TRUE(solver.step());
    if (n < 6)
    {
      // the error estimate is a difference of nearly equal numbers, so roundoff
      // (the order of summation) moves the step sizes by ~1e-13 relative
      EXPECT_NEAR(solver.t(), t_expected[n], 1e-11);
      EXPECT_NEAR(solver.y()[0], y0_expected[n], 1e-11);
    }
    if (n == 2)
    {
      // the dense output, in the middle of the third step
      double tm = 0.5 * (solver.t_old() + solver.t());
      EXPECT_NEAR(tm, 0.06093906093906095, 1e-13);
      auto y = solver.interpolate(tm);
      EXPECT_NEAR(y[0], 0.99814379032460254, 1e-13);
      EXPECT_NEAR(y[1], -0.060901353858332591, 1e-13);
    }
    n++;
  }
  EXPECT_EQ(n, 52);
  EXPECT_EQ(solver.t(), 10.0);
  EXPECT_NEAR(solver.y()[0], -0.8390702711327036, 1e-10);
  EXPECT_NEAR(solver.y()[1], 0.54402086344057665, 1e-10);
}

TEST(tracing, rk45_ignores_components_with_infinite_atol)
{
  const double inf = std::numeric_limits<double>::infinity();
  rk2 solver(oscillator, 0.0, {1.0, 0.0}, 10.0, 1e-6, {1e-9, inf});
  int n = 0;
  while (solver.status() == rk2::status_type::running)
  {
    solver.step();
    n++;
  }
  EXPECT_EQ(n, 45);
  EXPECT_NEAR(solver.y()[0], -0.83906652139824955, 1e-12);
  EXPECT_NEAR(solver.y()[1], 0.54402096390725641, 1e-12);
}

TEST(tracing, rk45_max_step)
{
  rk2 solver(oscillator, 0.0, {1.0, 0.0}, 10.0, 1e-6, {1e-9, 1e-9}, 0.1);
  int n = 0;
  while (solver.status() == rk2::status_type::running)
  {
    solver.step();
    n++;
  }
  EXPECT_EQ(n, 102);
  EXPECT_NEAR(solver.y()[0], -0.83907150357761573, 1e-12);
}

namespace
{

// B = (B0 tanh(z / L), 0, Bn), E = 0, in SI units: a thin current sheet
class sheet_fields : public emfields
{
public:
  sheet_fields(double L) : L_(L) {}

  double3 E(double t, double3 r) const override { return {0.0, 0.0, 0.0}; }

  double3 B(double t, double3 r) const override
  {
    return {B0 * std::tanh(r[2] / L_), 0.0, Bn};
  }

  double33 JB(double t, double3 r) const override
  {
    double33 jb = xt::zeros<double>({3, 3});
    jb(0, 2) = B0 / L_ / sqr(std::cosh(r[2] / L_));
    return jb;
  }

  std::string repr() const override { return "sheet_fields()"; }

  static constexpr double B0 = 20e-9, Bn = 5e-9;

private:
  double L_;
};

// a guiding center at the center of the sheet, u_par = 0.14 along z
tracing::particles sheet_seed()
{
  tracing::particles gcs;
  gcs.push_back(0, 0.0, {0.0, 0.0, 0.0}, {0.14, 2.0e6, 0.0},
                tracing::state_type::VALID);
  gcs.state(0) = tracing::with_gca(gcs.state(0));
  return gcs;
}

} // namespace

TEST(tracing, gca_stops_in_a_thin_current_sheet_and_not_in_a_thick_one)
{
  const double u_par = 0.14;
  for (double L : {2e6, 1e5})
  {
    sheet_fields fields(L);
    tracing::gca gca(fields, -constants::e, constants::m_e);
    auto gcs = sheet_seed();
    double t_final = 2.0 * L / (u_par * constants::c);
    gca.push(gcs, t_final, std::nullopt, std::nullopt, 1e-8, 0.1, false);
    if (L > 1e6)
    {
      EXPECT_EQ(gcs.state(0), tracing::with_gca(tracing::state_type::VALID));
      EXPECT_NEAR(gcs.t(0), t_final, 1e-12 * t_final);
    }
    else
    {
      EXPECT_EQ(gcs.state(0),
                tracing::with_gca(tracing::state_type::GCA_VIOLATED));
      // the bend of the field line at the center already says kappa^2 < 10
      EXPECT_EQ(gcs.t(0), 0.0);
    }
  }
}

TEST(tracing, gca_in_a_uniform_field)
{
  const double q = -constants::e, m = constants::m_e;
  const double B0 = 1e-8, u_par = 0.1, mu = 1e5, phi0 = 0.5;
  emfields_uniform fields(double3{0.0, 0.0, 0.0}, double3{0.0, 0.0, B0});
  tracing::gca gca(fields, q, m);

  tracing::particles gcs;
  gcs.push_back(0, 0.0, {0.0, 0.0, -1.0e3}, {u_par, mu, phi0},
                tracing::with_gca(tracing::state_type::VALID));
  const double gamma_ = std::sqrt(1.0 + u_par * u_par + 2.0 * mu * B0);
  const double om = -q * B0 / (gamma_ * m);
  const double t_final = 3.7 * 2.0 * constants::pi / std::abs(om);
  auto snaps = gca.push(gcs, t_final, 1e-3 * t_final, 1, 1e-8, 0.1, true);

  EXPECT_NEAR(gcs.t(0), t_final, 1e-12 * t_final);
  EXPECT_NEAR(gcs.u(0)[0], u_par, 1e-9);
  EXPECT_NEAR(gcs.u(0)[1], mu, 1e-9 * mu);
  double expected =
      std::atan2(std::sin(phi0 + om * t_final), std::cos(phi0 + om * t_final));
  EXPECT_NEAR(gcs.u(0)[2], expected, 1e-5);
  EXPECT_NEAR(gcs.r(0)[2], -1.0e3 + u_par * constants::c / gamma_ * t_final,
              1e-3);

  // every step is a snapshot, and z = 0 is crossed once, at the right time
  int n_interval = 0, n_equator = 0;
  for (std::size_t i = 0; i < snaps.size(); ++i)
  {
    EXPECT_TRUE(tracing::is_gca(snaps.state(i)));
    if (tracing::without_gca(snaps.state(i)) ==
        tracing::state_type::SNAPSHOT_INTERVAL)
    {
      n_interval++;
    }
    if (tracing::without_gca(snaps.state(i)) ==
        tracing::state_type::SNAPSHOT_EQUATOR)
    {
      n_equator++;
      EXPECT_NEAR(snaps.r(i)[2], 0.0, 1e-6);
      EXPECT_NEAR(snaps.t(i), 1.0e3 / (u_par * constants::c / gamma_), 1e-12);
    }
  }
  EXPECT_GE(n_interval, 1000);
  EXPECT_EQ(n_equator, 1);
}

TEST(tracing, gca_stops_at_an_event)
{
  emfields_uniform fields(double3{0.0, 0.0, 0.0}, double3{0.0, 0.0, 1e-8});
  tracing::gca gca(fields, -constants::e, constants::m_e);
  std::vector<std::unique_ptr<tracing::event>> events;
  events.push_back(std::make_unique<tracing::box_event>(
      double3{-1e9, -1e9, -1e9}, double3{1e9, 1e9, 1.0e5}));

  tracing::particles gcs;
  gcs.push_back(0, 0.0, {0.0, 0.0, 0.0}, {0.1, 1e5, 0.0},
                tracing::with_gca(tracing::state_type::VALID));
  gca.push(gcs, 1.0, std::nullopt, std::nullopt, 1e-8, 0.1, false, events);
  EXPECT_EQ(gcs.state(0),
            tracing::with_gca(tracing::state_type::OUT_OF_BOUNDS));
  EXPECT_LE(gcs.r(0)[2], 1.0e5);
  EXPECT_GT(gcs.r(0)[2], 0.0);
  EXPECT_LT(gcs.t(0), 1.0);
}

TEST(tracing, boris_advance_hands_off_when_asked)
{
  emfields_uniform fields(double3{0.0, 0.0, 0.0}, double3{0.0, 0.0, 1e-6});
  tracing::boris pusher(fields, -constants::e, constants::m_e);
  double t = 0.0, t_handoff = 5e-6;
  double3 x{0.0, 0.0, 0.0}, u{0.1, 0.0, 0.0};
  auto s = tracing::state_type::VALID;
  int step = 0;
  tracing::particles snapshots;
  tracing::handoff_check check =
      [&](double t_, const double3 &, const double3 &)
  { return t_ >= t_handoff; };

  auto why = pusher.advance(0, t, x, u, s, step, 1e-4, std::nullopt, 1e-7, 0.1,
                            std::nullopt, false, {}, snapshots, &check, 4);
  EXPECT_EQ(why, tracing::exit_reason::handoff);
  EXPECT_EQ(s, tracing::state_type::VALID); // no reason set
  EXPECT_GE(t, t_handoff);
  EXPECT_EQ(step % 4, 0);

  // without the check it carries on to t_final
  why = pusher.advance(0, t, x, u, s, step, 1e-4, std::nullopt, 1e-7, 0.1,
                       std::nullopt, false, {}, snapshots);
  EXPECT_EQ(why, tracing::exit_reason::finished);
  EXPECT_GE(t, 1e-4);
}

TEST(tracing, gca_advance_hands_off_on_violation)
{
  // far from a thin sheet, valid, moving towards it: GCA is violated on the way
  const double L = 1e5;
  sheet_fields fields(L);
  tracing::gca gca(fields, -constants::e, constants::m_e);
  auto run = [&](bool handoff)
  {
    double t = 0.0;
    double3 r{0.0, 0.0, 8.0 * L}, u{-0.14, 2.0e6, 0.0};
    auto s = tracing::with_gca(tracing::state_type::VALID);
    int step = 0;
    tracing::particles snapshots;
    auto why = gca.advance(0, t, r, u, s, step, 0.5, std::nullopt, std::nullopt,
                           1e-8, 0.1, false, {}, snapshots, handoff);
    return std::make_tuple(why, s, t, r);
  };

  auto [why, s, t, r] = run(false);
  EXPECT_EQ(why, tracing::exit_reason::terminal);
  EXPECT_EQ(s, tracing::with_gca(tracing::state_type::GCA_VIOLATED));
  EXPECT_LT(t, 0.5);
  EXPECT_GT(t, 0.0);

  auto [why2, s2, t2, r2] = run(true);
  EXPECT_EQ(why2, tracing::exit_reason::handoff);
  EXPECT_EQ(s2, tracing::with_gca(tracing::state_type::VALID));
  EXPECT_EQ(t2, t); // the same last valid step
  EXPECT_EQ(r2[2], r[2]);

  // a violation at the start is a handoff, too
  double t0 = 0.0;
  double3 r0{0.0, 0.0, 0.0}, u0{0.14, 2.0e6, 0.0};
  auto s0 = tracing::with_gca(tracing::state_type::VALID);
  int step0 = 0;
  tracing::particles snapshots;
  EXPECT_EQ(gca.advance(0, t0, r0, u0, s0, step0, 0.5, std::nullopt,
                        std::nullopt, 1e-8, 0.1, false, {}, snapshots, true),
            tracing::exit_reason::handoff);
  EXPECT_EQ(t0, 0.0);
}
