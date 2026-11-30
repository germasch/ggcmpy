
#pragma once

#include <openggcm/constants.hxx>
#include <openggcm/util.hxx>

#include <xtensor/containers/xtensor.hpp>

#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace openggcm
{

// Electromagnetic fields, as functions of time t (in seconds, from the start of
// the simulation) and position r. Fields that do not depend on time ignore t.
class emfields
{
public:
  virtual ~emfields() = default;

  virtual double3 E(double t, double3 r) const = 0;
  virtual double3 B(double t, double3 r) const = 0;

  // Jacobian of B, with J(i, j) = dB_i / dx_j. NaN for fields without one.
  virtual double33 JB(double t, double3 r) const
  {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    double33 J;
    for (std::size_t i = 0; i < 3; i++)
    {
      for (std::size_t j = 0; j < 3; j++)
      {
        J(i, j) = nan;
      }
    }
    return J;
  }

  virtual std::string repr() const = 0;
};

class emfields_uniform : public emfields
{
public:
  emfields_uniform(double3 E_0, double3 B_0) : _E_0(E_0), _B_0(B_0) {}

  double3 E(double t, double3 r) const override { return _E_0; }
  double3 B(double t, double3 r) const override { return _B_0; }
  double33 JB(double t, double3 r) const override { return {}; }

  std::string repr() const override
  {
    return "emfields_uniform(E_0=[" + std::to_string(_E_0[0]) + ", " +
           std::to_string(_E_0[1]) + ", " + std::to_string(_E_0[2]) +
           "], B_0=[" + std::to_string(_B_0[0]) + ", " +
           std::to_string(_B_0[1]) + ", " + std::to_string(_B_0[2]) + "])";
  }

private:
  double3 _E_0;
  double3 _B_0;
};

class emfields_dipole : public emfields
{
public:
  emfields_dipole(double3 m) : m_(m) {}

  double3 E(double t, double3 r) const override { return {}; }
  double3 B(double t, double3 r) const override
  {
    double rnorm = norm(r);
    double3 rhat = r / rnorm;
    return constants::mu0 / (4.0 * constants::pi) *
           (3.0 * dot(m_, rhat) * rhat - m_) / std::pow(rnorm, 3);
  }

  // Analytic Jacobian of B, with J(i, j) = dB_i / dx_j
  double33 JB(double t, double3 r) const override
  {
    double rnorm = norm(r);
    double rn5 = std::pow(rnorm, 5), rn7 = std::pow(rnorm, 7);
    double mr = dot(m_, r);
    double k = constants::mu0 / (4.0 * constants::pi);
    double33 J;
    for (std::size_t i = 0; i < 3; i++)
    {
      for (std::size_t j = 0; j < 3; j++)
      {
        J(i, j) = k * (3.0 * r[i] * m_[j] / rn5 + 3.0 * m_[i] * r[j] / rn5 +
                       (i == j ? 3.0 * mr / rn5 : 0.0) -
                       15.0 * mr * r[i] * r[j] / rn7);
      }
    }
    return J;
  }

  std::string repr() const override
  {
    return "emfields_dipole(m=[" + std::to_string(m_[0]) + ", " +
           std::to_string(m_[1]) + ", " + std::to_string(m_[2]) + "])";
  }

private:
  double3 m_; // magnetic moment
};

// A Harris-like current sheet, B = (B0 tanh(z / L), 0, Bn), E = 0, with the
// analytic Jacobian. For tests and examples of where the guiding-center
// approximation breaks down: at the center of the sheet the field line has the
// radius of curvature R_c = L Bn / B0.
class emfields_harris_sheet : public emfields
{
public:
  emfields_harris_sheet(double B0, double Bn, double L)
      : B0_(B0), Bn_(Bn), L_(L)
  {
  }

  double3 E(double t, double3 r) const override { return {}; }
  double3 B(double t, double3 r) const override
  {
    return {B0_ * std::tanh(r[2] / L_), 0.0, Bn_};
  }

  double33 JB(double t, double3 r) const override
  {
    double33 J = xt::zeros<double>({3, 3});
    J(0, 2) = B0_ / L_ / sqr(std::cosh(r[2] / L_));
    return J;
  }

  std::string repr() const override
  {
    return "emfields_harris_sheet(B0=" + std::to_string(B0_) +
           ", Bn=" + std::to_string(Bn_) + ", L=" + std::to_string(L_) + ")";
  }

private:
  double B0_, Bn_, L_;
};

namespace interpolate
{

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// Index returned for a position outside the grid.
constexpr std::size_t out_of_bounds = std::size_t(-1);

template <typename Container> class cic_weights
{
public:
  cic_weights(Container &&crd) : crd_(std::forward<Container>(crd)) {}

  std::pair<std::size_t, double2> operator()(double x) const
  {
    auto it = std::upper_bound(crd_.data(), crd_.data() + crd_.size(), x);
    std::size_t i = std::distance(crd_.data(), it) - 1;
    if (i >= crd_.size() - 1)
    {
      return {out_of_bounds, {NaN, NaN}};
    }
    double w1 = (x - crd_(i)) / (crd_(i + 1) - crd_(i));
    double w0 = 1.0 - w1;
    return {i, {w0, w1}};
  }

private:
  Container crd_;
};

template <typename Container>
cic_weights(Container &&crd) -> cic_weights<Container>;

// Stencil of a 3-point TSC weight in one direction: the first node index, the
// three weights, and their derivatives with respect to the coordinate.
struct tsc_stencil
{
  std::size_t i;
  double3 w;
  double3 dw;
};

template <typename Container> class tsc_weights
{
public:
  tsc_weights(Container &&crd) : crd_(std::forward<Container>(crd)) {}

  std::pair<std::size_t, double3> operator()(double x) const
  {
    auto s = with_derivatives(x);
    return {s.i, s.w};
  }

  tsc_stencil with_derivatives(double x) const
  {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    const tsc_stencil missing{out_of_bounds, {nan, nan, nan}, {nan, nan, nan}};

    auto it = std::lower_bound(crd_.data(), crd_.data() + crd_.size(), x);
    auto i = std::distance(crd_.data(), it) - 1;
    if (i < 0 || i >= crd_.size() - 1)
    {
      return missing;
    }
    assert(crd_(i) < x && x <= crd_(i + 1));
    double dx_cell = crd_(i + 1) - crd_(i);
    double h = (x - crd_(i)) / dx_cell;
    if (h >= 0.5)
    {
      i++;
      h -= 1.0;
    }

    if (i < 1 || i >= crd_.size() - 1)
    {
      return missing;
    }

    double wm = 0.5 * sqr(0.5 - h);
    double wp = 0.5 * sqr(0.5 + h);
    double w0 = 1.0 - wm - wp;
    // dh/dx = 1 / dx_cell, and d(w)/dh = (-(0.5 - h), -2h, 0.5 + h)
    double3 dw{-(0.5 - h) / dx_cell, -2.0 * h / dx_cell, (0.5 + h) / dx_cell};
    return {std::size_t(i - 1), {wm, w0, wp}, dw};
  }

private:
  Container crd_;
};

template <typename Container>
tsc_weights(Container &&crd) -> tsc_weights<Container>;

} // namespace interpolate

template <typename Container1d, typename Container3d>
class emfields_yee : public emfields
{
public:
  using array1d = Container1d;
  using array3d = Container3d;

  emfields_yee(array3d e1x, array3d e1y, array3d e1z, array3d b1x, array3d b1y,
               array3d b1z, array1d x, array1d y, array1d z, array1d x_nc,
               array1d y_nc, array1d z_nc)
      : e1x_(e1x), e1y_(e1y), e1z_(e1z), b1x_(b1x), b1y_(b1y), b1z_(b1z), x_(x),
        y_(y), z_(z), x_nc_(x_nc), y_nc_(y_nc), z_nc_(z_nc)
  {
  }

protected:
  array3d e1x_, e1y_, e1z_;
  array3d b1x_, b1y_, b1z_;
  array1d x_, y_, z_;
  array1d x_nc_, y_nc_, z_nc_;
};

template <typename Container1d, typename Container3d>
class emfields_yee_cic : public emfields_yee<Container1d, Container3d>
{
public:
  using base_type = emfields_yee<Container1d, Container3d>;
  using typename base_type::array1d;
  using typename base_type::array3d;

  using base_type::base_type;

  // The data are a single time (the frame), so t is ignored.
  double3 E(double t, double3 r) const override
  {
    return {interpolate(r, this->e1x_, this->x_, this->y_nc_, this->z_nc_),
            interpolate(r, this->e1y_, this->x_nc_, this->y_, this->z_nc_),
            interpolate(r, this->e1z_, this->x_nc_, this->y_nc_, this->z_)};
  }

  double3 B(double t, double3 r) const override
  {
    return {interpolate(r, this->b1x_, this->x_nc_, this->y_, this->z_),
            interpolate(r, this->b1y_, this->x_, this->y_nc_, this->z_),
            interpolate(r, this->b1z_, this->x_, this->y_, this->z_nc_)};
  }

  std::string repr() const override { return "emfields_yee_cic()"; }

private:
  static double interpolate(const double3 &r, const array3d &f,
                            const array1d &x, const array1d &y,
                            const array1d &z)
  {
    auto [ix, wx] = interpolate::cic_weights(x)(r(0));
    auto [iy, wy] = interpolate::cic_weights(y)(r(1));
    auto [iz, wz] = interpolate::cic_weights(z)(r(2));
    if (ix == interpolate::out_of_bounds || iy == interpolate::out_of_bounds ||
        iz == interpolate::out_of_bounds)
    {
      return interpolate::NaN;
    }

    return (f(ix + 0, iy + 0, iz + 0) * wx[0] * wy[0] * wz[0] +
            f(ix + 1, iy + 0, iz + 0) * wx[1] * wy[0] * wz[0] +
            f(ix + 0, iy + 1, iz + 0) * wx[0] * wy[1] * wz[0] +
            f(ix + 1, iy + 1, iz + 0) * wx[1] * wy[1] * wz[0] +
            f(ix + 0, iy + 0, iz + 1) * wx[0] * wy[0] * wz[1] +
            f(ix + 1, iy + 0, iz + 1) * wx[1] * wy[0] * wz[1] +
            f(ix + 0, iy + 1, iz + 1) * wx[0] * wy[1] * wz[1] +
            f(ix + 1, iy + 1, iz + 1) * wx[1] * wy[1] * wz[1]);
  }
};

template <typename Container1d, typename Container3d>
class emfields_yee_tsc : public emfields_yee<Container1d, Container3d>
{
public:
  using base_type = emfields_yee<Container1d, Container3d>;
  using typename base_type::array1d;
  using typename base_type::array3d;

  using base_type::base_type;

  // The data are a single time (the frame), so t is ignored.
  double3 E(double t, double3 r) const override
  {
    return {interpolate(r, this->e1x_, this->x_, this->y_nc_, this->z_nc_),
            interpolate(r, this->e1y_, this->x_nc_, this->y_, this->z_nc_),
            interpolate(r, this->e1z_, this->x_nc_, this->y_nc_, this->z_)};
  }

  double3 B(double t, double3 r) const override
  {
    return {interpolate(r, this->b1x_, this->x_nc_, this->y_, this->z_),
            interpolate(r, this->b1y_, this->x_, this->y_nc_, this->z_),
            interpolate(r, this->b1z_, this->x_, this->y_, this->z_nc_)};
  }

  // Jacobian of B, with J(i, j) = dB_i / dx_j, in grid coordinates. Rows are
  // NaN where a stencil leaves the grid, as for B.
  double33 JB(double t, double3 r) const override
  {
    double33 J;
    double3 g0 = gradient(r, this->b1x_, this->x_nc_, this->y_, this->z_);
    double3 g1 = gradient(r, this->b1y_, this->x_, this->y_nc_, this->z_);
    double3 g2 = gradient(r, this->b1z_, this->x_, this->y_, this->z_nc_);
    for (std::size_t j = 0; j < 3; j++)
    {
      J(0, j) = g0[j];
      J(1, j) = g1[j];
      J(2, j) = g2[j];
    }
    return J;
  }

  std::string repr() const override { return "emfields_yee_tsc()"; }

private:
  static double interpolate(const double3 &r, const array3d &f,
                            const array1d &x, const array1d &y,
                            const array1d &z)
  {
    auto [ix, wx] = interpolate::tsc_weights(x)(r(0));
    auto [iy, wy] = interpolate::tsc_weights(y)(r(1));
    auto [iz, wz] = interpolate::tsc_weights(z)(r(2));
    if (ix == interpolate::out_of_bounds || iy == interpolate::out_of_bounds ||
        iz == interpolate::out_of_bounds)
    {
      return interpolate::NaN;
    }

    return (f(ix + 0, iy + 0, iz + 0) * wx[0] * wy[0] * wz[0] +
            f(ix + 1, iy + 0, iz + 0) * wx[1] * wy[0] * wz[0] +
            f(ix + 2, iy + 0, iz + 0) * wx[2] * wy[0] * wz[0] +
            f(ix + 0, iy + 1, iz + 0) * wx[0] * wy[1] * wz[0] +
            f(ix + 1, iy + 1, iz + 0) * wx[1] * wy[1] * wz[0] +
            f(ix + 2, iy + 1, iz + 0) * wx[2] * wy[1] * wz[0] +
            f(ix + 0, iy + 2, iz + 0) * wx[0] * wy[2] * wz[0] +
            f(ix + 1, iy + 2, iz + 0) * wx[1] * wy[2] * wz[0] +
            f(ix + 2, iy + 2, iz + 0) * wx[2] * wy[2] * wz[0] +
            f(ix + 0, iy + 0, iz + 1) * wx[0] * wy[0] * wz[1] +
            f(ix + 1, iy + 0, iz + 1) * wx[1] * wy[0] * wz[1] +
            f(ix + 2, iy + 0, iz + 1) * wx[2] * wy[0] * wz[1] +
            f(ix + 0, iy + 1, iz + 1) * wx[0] * wy[1] * wz[1] +
            f(ix + 1, iy + 1, iz + 1) * wx[1] * wy[1] * wz[1] +
            f(ix + 2, iy + 1, iz + 1) * wx[2] * wy[1] * wz[1] +
            f(ix + 0, iy + 2, iz + 1) * wx[0] * wy[2] * wz[1] +
            f(ix + 1, iy + 2, iz + 1) * wx[1] * wy[2] * wz[1] +
            f(ix + 2, iy + 2, iz + 1) * wx[2] * wy[2] * wz[1] +
            f(ix + 0, iy + 0, iz + 2) * wx[0] * wy[0] * wz[2] +
            f(ix + 1, iy + 0, iz + 2) * wx[1] * wy[0] * wz[2] +
            f(ix + 2, iy + 0, iz + 2) * wx[2] * wy[0] * wz[2] +
            f(ix + 0, iy + 1, iz + 2) * wx[0] * wy[1] * wz[2] +
            f(ix + 1, iy + 1, iz + 2) * wx[1] * wy[1] * wz[2] +
            f(ix + 2, iy + 1, iz + 2) * wx[2] * wy[1] * wz[2] +
            f(ix + 0, iy + 2, iz + 2) * wx[0] * wy[2] * wz[2] +
            f(ix + 1, iy + 2, iz + 2) * wx[1] * wy[2] * wz[2] +
            f(ix + 2, iy + 2, iz + 2) * wx[2] * wy[2] * wz[2]);
  }

  // Gradient of the interpolated field f at r, from the analytic derivatives of
  // the TSC weights. Returns NaN if any stencil leaves the grid.
  static double3 gradient(const double3 &r, const array3d &f, const array1d &x,
                          const array1d &y, const array1d &z)
  {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    auto sx = interpolate::tsc_weights(x).with_derivatives(r(0));
    auto sy = interpolate::tsc_weights(y).with_derivatives(r(1));
    auto sz = interpolate::tsc_weights(z).with_derivatives(r(2));
    if (sx.i == interpolate::out_of_bounds ||
        sy.i == interpolate::out_of_bounds ||
        sz.i == interpolate::out_of_bounds)
    {
      return {nan, nan, nan};
    }

    double3 g{0.0, 0.0, 0.0};
    for (std::size_t c = 0; c < 3; c++)
    {
      for (std::size_t b = 0; b < 3; b++)
      {
        for (std::size_t a = 0; a < 3; a++)
        {
          double fv = f(sx.i + a, sy.i + b, sz.i + c);
          g[0] += fv * sx.dw[a] * sy.w[b] * sz.w[c];
          g[1] += fv * sx.w[a] * sy.dw[b] * sz.w[c];
          g[2] += fv * sx.w[a] * sy.w[b] * sz.dw[c];
        }
      }
    }
    return g;
  }
};

// Linear interpolation in time between two fields: f1 at t1 and f2 at t2, with
// weight a = (t - t1) / (t2 - t1) on f2. Outside [t1, t2] the weights are
// extrapolated, not clamped. The fields are referenced, not copied, so they
// must outlive this object.
class emfields_linear_in_time : public emfields
{
public:
  emfields_linear_in_time(const emfields &f1, const emfields &f2, double t1,
                          double t2)
      : f1_(f1), f2_(f2), t1_(t1), t2_(t2)
  {
    if (t1 == t2)
    {
      throw std::invalid_argument(
          "emfields_linear_in_time: t1 and t2 must differ");
    }
  }

  double3 E(double t, double3 r) const override
  {
    auto [w1, w2] = weights(t);
    return w1 * f1_.get().E(t1_, r) + w2 * f2_.get().E(t2_, r);
  }

  double3 B(double t, double3 r) const override
  {
    auto [w1, w2] = weights(t);
    return w1 * f1_.get().B(t1_, r) + w2 * f2_.get().B(t2_, r);
  }

  double33 JB(double t, double3 r) const override
  {
    auto [w1, w2] = weights(t);
    return w1 * f1_.get().JB(t1_, r) + w2 * f2_.get().JB(t2_, r);
  }

  std::string repr() const override
  {
    return "emfields_linear_in_time(" + f1_.get().repr() + ", " +
           f2_.get().repr() + ", t1=" + std::to_string(t1_) +
           ", t2=" + std::to_string(t2_) + ")";
  }

private:
  // weights (1 - a, a) for f1 and f2 at time t
  std::pair<double, double> weights(double t) const
  {
    double a = (t - t1_) / (t2_ - t1_);
    return {1.0 - a, a};
  }

  std::reference_wrapper<const emfields> f1_, f2_;
  double t1_, t2_;
};

} // namespace openggcm
