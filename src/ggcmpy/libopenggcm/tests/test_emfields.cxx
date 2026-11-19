
#include <gtest/gtest.h>

#include <openggcm/emfields.hxx>

using namespace openggcm;

TEST(EmfieldsTest, ConstantFields)
{
  double3 E_0 = {1.0, 2.0, 3.0};
  double3 B_0 = {4.0, 5.0, 6.0};
  emfields_uniform fields(E_0, B_0);

  EXPECT_EQ(fields.E(0.0, {0.0, 0.0, 0.0}), E_0);
  EXPECT_EQ(fields.B(0.0, {0.0, 0.0, 0.0}), B_0);
}

TEST(interpolate, cic_weights)
{
  xt::xtensor<double, 1> crd = {1.0, 2.0, 4.0};
  interpolate::cic_weights weights(crd);

  {
    auto [i, w] = weights(2.5);
    EXPECT_EQ(i, 1);
    EXPECT_NEAR(w[0], 0.75, 1e-10);
    EXPECT_NEAR(w[1], 0.25, 1e-10);
  }

  {
    auto [i, w] = weights(.5);
    EXPECT_EQ(i, interpolate::out_of_bounds);
    EXPECT_TRUE(std::isnan(w[0]));
    EXPECT_TRUE(std::isnan(w[1]));
  }

  {
    auto [i, w] = weights(4.5);
    EXPECT_EQ(i, interpolate::out_of_bounds);
    EXPECT_TRUE(std::isnan(w[0]));
    EXPECT_TRUE(std::isnan(w[1]));
  }
}

TEST(interpolate, tsc_weights)
{
  xt::xtensor<double, 1> crd = {1.0, 2.0, 3.0};
  interpolate::tsc_weights weights(crd);

  {
    auto [i, w] = weights(2.0);
    EXPECT_EQ(i, 0);
    EXPECT_NEAR(w[0], 0.125, 1e-10);
    EXPECT_NEAR(w[1], 0.75, 1e-10);
    EXPECT_NEAR(w[2], 0.125, 1e-10);
  }

  {
    auto [i, w] = weights(1.5);
    EXPECT_EQ(i, 0);
    EXPECT_NEAR(w[0], 0.5, 1e-10);
    EXPECT_NEAR(w[1], 0.5, 1e-10);
    EXPECT_NEAR(w[2], 0.0, 1e-10);
  }

  {
    auto [i, w] = weights(1.2);
    EXPECT_EQ(i, interpolate::out_of_bounds);
    EXPECT_TRUE(std::isnan(w[0]));
    EXPECT_TRUE(std::isnan(w[1]));
    EXPECT_TRUE(std::isnan(w[2]));
  }

  {
    auto [i, w] = weights(2.8);
    EXPECT_EQ(i, interpolate::out_of_bounds);
    EXPECT_TRUE(std::isnan(w[0]));
    EXPECT_TRUE(std::isnan(w[1]));
    EXPECT_TRUE(std::isnan(w[2]));
  }
}

TEST(EmfieldsTest, OutsideDomainIsNaN)
{
  using array1d = xt::xtensor<double, 1>;
  using array3d = xt::xtensor<double, 3>;
  array1d x = {0.0, 1.0, 2.0, 3.0};
  array3d f = xt::ones<double>({4, 4, 4});

  emfields_yee_cic<array1d, array3d> cic(f, f, f, f, f, f, x, x, x, x, x, x);
  emfields_yee_tsc<array1d, array3d> tsc(f, f, f, f, f, f, x, x, x, x, x, x);

  double3 inside = {1.5, 1.5, 1.5};
  double3 below = {-0.5, 1.5, 1.5};
  double3 above = {3.5, 1.5, 1.5};

  EXPECT_NEAR(cic.B(0.0, inside)[0], 1.0, 1e-10);
  EXPECT_NEAR(tsc.B(0.0, inside)[0], 1.0, 1e-10);

  for (const auto &r : {below, above})
  {
    EXPECT_TRUE(std::isnan(cic.E(0.0, r)[0]));
    EXPECT_TRUE(std::isnan(cic.B(0.0, r)[0]));
    EXPECT_TRUE(std::isnan(tsc.E(0.0, r)[0]));
    EXPECT_TRUE(std::isnan(tsc.B(0.0, r)[0]));
  }
}

TEST(EmfieldsTest, LinearInTimeInterpolatesAndExtrapolates)
{
  emfields_uniform f1({0.0, 0.0, 0.0}, {1.0, 2.0, 3.0});
  emfields_uniform f2({0.0, 0.0, 0.0}, {3.0, 2.0, 1.0});
  emfields_linear_in_time lin(f1, f2, 0.0, 2.0);

  // at the midpoint, the mean of the two fields
  double3 mid = lin.B(1.0, {0.0, 0.0, 0.0});
  EXPECT_NEAR(mid[0], 2.0, 1e-12);
  EXPECT_NEAR(mid[1], 2.0, 1e-12);
  EXPECT_NEAR(mid[2], 2.0, 1e-12);

  // the ends give the fields themselves
  EXPECT_EQ(lin.B(0.0, {0.0, 0.0, 0.0}), f1.B(0.0, {0.0, 0.0, 0.0}));
  EXPECT_EQ(lin.B(2.0, {0.0, 0.0, 0.0}), f2.B(0.0, {0.0, 0.0, 0.0}));

  // outside [t1, t2] the weights are extrapolated linearly: a = 1.5 here
  double3 ext = lin.B(3.0, {0.0, 0.0, 0.0});
  EXPECT_NEAR(ext[0], 4.0, 1e-12);
  EXPECT_NEAR(ext[1], 2.0, 1e-12);
  EXPECT_NEAR(ext[2], 0.0, 1e-12);
}

TEST(EmfieldsTest, LinearInTimeRejectsEqualTimes)
{
  emfields_uniform f({0.0, 0.0, 0.0}, {1.0, 2.0, 3.0});
  EXPECT_THROW(emfields_linear_in_time(f, f, 1.0, 1.0), std::invalid_argument);
}
