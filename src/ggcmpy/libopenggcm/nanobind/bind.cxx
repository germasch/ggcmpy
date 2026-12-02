
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <openggcm/emfields.hxx>
#include <openggcm/tracing/boris.hxx>
#include <openggcm/tracing/events.hxx>
#include <openggcm/tracing/gca.hxx>
#include <openggcm/tracing/guiding_center.hxx>
#include <openggcm/tracing/particle.hxx>
#include <openggcm/tracing/tracer.hxx>

#include <nanobind/stl/detail/nb_array.h>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor/containers/xfixed.hpp>

template <typename T>
using nb_ndarray_type = nanobind::ndarray<T, nanobind::any_contig>;

namespace detail
{
template <typename T>
std::vector<std::size_t> shape_from_nb(const nb_ndarray_type<T> &a)
{
  std::vector<std::size_t> shape(a.ndim());
  for (std::size_t i = 0; i < a.ndim(); ++i)
  {
    shape[i] = a.shape(i);
  }
  return shape;
}

template <typename T>
xt::layout_type layout_from_nb(const nb_ndarray_type<T> &a)
{
  size_t ndim = a.ndim();

  // 0D or 1D arrays are contiguous in both definitions
  if (ndim <= 1)
  {
    return xt::layout_type::row_major; // F as well...
  }

  // Expected stride for the next dimension
  std::size_t expected_c_stride = 1;
  std::size_t expected_f_stride = 1;

  // Check C-Contiguous (Row-Major): Strides increase from right to left
  bool is_c_contig = true;
  for (int i = (int)ndim - 1; i >= 0; --i)
  {
    if (a.stride(i) != expected_c_stride)
    {
      is_c_contig = false;
    }
    expected_c_stride *= a.shape(i);
  }
  if (is_c_contig)
  {
    return xt::layout_type::row_major;
  }

  // Check F-Contiguous (Column-Major): Strides increase from left to right
  bool is_f_contig = true;
  for (size_t i = 0; i < ndim; ++i)
  {
    if (a.stride(i) != expected_f_stride)
    {
      is_f_contig = false;
    }
    expected_f_stride *= a.shape(i);
  }
  if (is_f_contig)
  {
    return xt::layout_type::column_major;
  }

  return xt::layout_type::any; // should never happen
}

} // namespace detail

template <typename T> auto xt_adapt_ndarray(nb_ndarray_type<T> arr)
{
  return xt::adapt_smart_ptr<xt::layout_type::dynamic>(
      arr.data(), detail::shape_from_nb(arr),
      std::make_unique<nb_ndarray_type<T>>(arr), detail::layout_from_nb(arr));
}

// template <typename T>
// using xt_ndarray =
//   decltype(xt_adapt_ndarray(std::declval<nb_ndarray_type<T>>()));

template <typename T>
using xt_ndarray =
    xt::xarray_adaptor<xt::xbuffer_adaptor<T *, xt::smart_ownership,
                                           std::unique_ptr<nb_ndarray_type<T>>>,
                       xt::layout_type::dynamic, std::vector<std::size_t>>;

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

template <typename Type, size_t Size>
struct type_caster<xt::xtensor_fixed<Type, xt::xshape<Size>>>
    : array_caster<xt::xtensor_fixed<Type, xt::xshape<Size>>, Type, Size>
{
};

template <typename T> struct type_caster<xt::xarray<T>>
{
  NB_TYPE_CASTER(xt::xarray<T>,
                 const_name("xt::xarray<") + const_name<T>() + const_name(">"));

  bool from_python(handle src, uint8_t flags, cleanup_list *cleanup) noexcept
  {
    auto ndarray_caster = make_caster<nb_ndarray_type<T>>();
    if (!ndarray_caster.from_python(src, flags, cleanup))
    {
      return false;
    }

    value = xt_adapt_ndarray(ndarray_caster.value);
    return true;
  };
};

// template <typename T>
// struct type_caster<xt_ndarray<T>>
// {
//   NB_TYPE_CASTER(xt_ndarray<T>, const_name("xt_ndarray<") + const_name<T>() +
//                                   const_name(">&&"));

//   bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept
//   {
//     auto ndarray_caster = make_caster<nb_ndarray_type<T>>();
//     if (!ndarray_caster.from_python(src, flags, cleanup)) {
//       return false;
//     }

//     value = xt_adapt_ndarray(ndarray_caster.value);
//     return true;
//   };
// };

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

namespace nb = nanobind;
using namespace nb::literals;
using namespace openggcm;
using namespace openggcm::tracing;

namespace test
{
class test_ndarray
{
public:
  test_ndarray(nb::ndarray<double, nb::ndim<1>> arr) : arr_(arr) {}

  double operator[](std::size_t i) const { return arr_(i); }

private:
  nb::ndarray<double, nb::ndim<1>> arr_;
};

class test_xtadapt
{
public:
  test_xtadapt(nb_ndarray_type<double> a) : a_xt_(xt_adapt_ndarray(a)) {}

  double operator()(std::size_t i) const { return a_xt_(i); }
  double operator()(std::size_t i, std::size_t j) const { return a_xt_(i, j); }

  std::string repr() const
  {
    std::string rv = "test_xtadapt(shape=[";
    auto shape = a_xt_.shape();
    for (std::size_t i = 0; i < shape.size(); ++i)
    {
      rv += std::to_string(shape[i]);
      if (i < shape.size() - 1)
      {
        rv += ", ";
      }
    }
    rv += "])";
    return rv;
  }

private:
  xt_ndarray<double> a_xt_;
};
} // namespace test

// Copy a 3x3 Jacobian into a new numpy array that owns its data
static nb::ndarray<nb::numpy, double, nb::ndim<2>>
jb_to_numpy(const double33 &J)
{
  auto *data = new double[9];
  for (std::size_t i = 0; i < 3; i++)
  {
    for (std::size_t j = 0; j < 3; j++)
    {
      data[3 * i + j] = J(i, j);
    }
  }
  nb::capsule owner(data, [](void *p) noexcept
                    { delete[] static_cast<double *>(p); });
  return nb::ndarray<nb::numpy, double, nb::ndim<2>>(data, {3, 3}, owner);
}

// Converts a length-3 array (a position or vector) to double3
double3 to_double3(nb_ndarray_type<const double> a)
{
  auto v = xt_adapt_ndarray(a);
  if (v.shape(0) != 3)
  {
    throw std::invalid_argument("expected an array of length 3");
  }
  return double3{v(0), v(1), v(2)};
}

NB_MODULE(_openggcm, m)
{
  m.def("xt_fixed_from_python",
        [](xt::xtensor_fixed<double, xt::xshape<3>> a) { return a; });

  m.def("xt_array_from_python",
        [](xt::xarray<double> a)
        {
          return "xt::array ndim=" + std::to_string(a.dimension());
          a(1) = 99.;
        });

  m.def("xt_ndarray_from_python_manual",
        [](nb_ndarray_type<double> a)
        {
          auto a_xt = xt_adapt_ndarray(a);
          a_xt(1) = 99.;
          return "xt_ndarray ndim=" + std::to_string(a_xt.dimension());
        });

  // m.def("xt_ndarray_from_python", [](xt_ndarray<double>&& a) {
  //   a(1) = 99.;
  //   return "xt_ndarray ndim=" + std::to_string(a.dimension());
  // });

  nb::class_<test::test_ndarray>(m, "test_ndarray")
      .def(nb::init<nb::ndarray<double, nb::ndim<1>>>())
      .def("__getitem__", &test::test_ndarray::operator[], "i"_a);

  nb::class_<test::test_xtadapt>(m, "test_xtadapt")
      .def(nb::init<nb_ndarray_type<double>>(), nb::arg().noconvert())
      .def("__getitem__",
           [](test::test_xtadapt &self, std::size_t i) { return self(i); })
      .def("__getitem__",
           [](test::test_xtadapt &self, std::tuple<std::size_t> idx)
           { return self(std::get<0>(idx)); })
      .def("__getitem__", [](test::test_xtadapt &self,
                             std::tuple<std::size_t, std::size_t> idx)
           { return self(std::get<0>(idx), std::get<1>(idx)); })
      .def("__repr__", &test::test_xtadapt::repr);

  nb::class_<emfields>(m, "emfields")
      .def("E", &emfields::E, "t"_a, "r"_a)
      .def("B", &emfields::B, "t"_a, "r"_a)
      .def(
          "JB", [](const emfields &self, double t, double3 r)
          { return jb_to_numpy(self.JB(t, r)); }, "t"_a, "r"_a,
          "Jacobian of B, JB[i, j] = dB_i / dx_j; NaN if the field has none")
      .def("__repr__", &emfields::repr);

  nb::class_<emfields_uniform, emfields>(m, "emfields_uniform")
      .def(nb::init<double3, double3>(), "E_0"_a = double3{0.0, 0.0, 0.0},
           "B_0"_a = double3{0.0, 0.0, 0.0});

  nb::class_<emfields_dipole, emfields>(m, "emfields_dipole")
      .def(nb::init<double3>(), "m"_a);

  nb::class_<emfields_harris_sheet, emfields>(m, "emfields_harris_sheet")
      .def(nb::init<double, double, double>(), "B0"_a, "Bn"_a, "L"_a);

  using array1d = nb::ndarray<const double, nb::ndim<1>, nb::any_contig>;
  using array3d = nb::ndarray<const double, nb::ndim<3>, nb::any_contig>;

  nb::class_<emfields_yee<array1d, array3d>, emfields>(m, "emfields_yee");

  nb::class_<emfields_yee_cic<array1d, array3d>,
             emfields_yee<array1d, array3d>>(m, "emfields_yee_cic")
      .def(nb::init<array3d, array3d, array3d, array3d, array3d, array3d,
                    array1d, array1d, array1d, array1d, array1d, array1d>(),
           "e1x"_a, "e1y"_a, "e1z"_a, "b1x"_a, "b1y"_a, "b1z"_a, "x"_a, "y"_a,
           "z"_a, "x_nc"_a, "y_nc"_a, "z_nc"_a);

  nb::class_<emfields_yee_tsc<array1d, array3d>,
             emfields_yee<array1d, array3d>>(m, "emfields_yee_tsc")
      .def(nb::init<array3d, array3d, array3d, array3d, array3d, array3d,
                    array1d, array1d, array1d, array1d, array1d, array1d>(),
           "e1x"_a, "e1y"_a, "e1z"_a, "b1x"_a, "b1y"_a, "b1z"_a, "x"_a, "y"_a,
           "z"_a, "x_nc"_a, "y_nc"_a, "z_nc"_a);

  // the fields are referenced, so the Python objects for f1 and f2 must outlive
  // this one
  nb::class_<emfields_linear_in_time, emfields>(m, "emfields_linear_in_time")
      .def(nb::init<const emfields &, const emfields &, double, double>(),
           "f1"_a, "f2"_a, "t1"_a, "t2"_a, nb::keep_alive<1, 2>(),
           nb::keep_alive<1, 3>());

  // ==================================================================
  // tracing submodule
  nb::module_ tracing = m.def_submodule("tracing", "tracing submodule");

  // ------------------------------------------------------------------
  // particles
  nb::class_<particles>(tracing, "particles")
      .def(nb::new_(
               [](nb_ndarray_type<const std::size_t> id,
                  nb_ndarray_type<const double> t,
                  nb_ndarray_type<const double> r,
                  nb_ndarray_type<const double> u,
                  nb_ndarray_type<const std::int32_t> state)
               {
                 return new particles(xt_adapt_ndarray(id), xt_adapt_ndarray(t),
                                      xt_adapt_ndarray(r), xt_adapt_ndarray(u),
                                      xt_adapt_ndarray(state));
               }),
           "id"_a, "t"_a, "r"_a, "u"_a, "state"_a)
      .def("__repr__", &particles::repr)
      .def("__len__", [](const particles &p) { return p.size(); })
      .def_prop_ro("t", [](particles &p) { return p.t(); })
      .def_prop_ro("r", [](particles &p) { return p.r(); })
      .def_prop_ro("u", [](particles &p) { return p.u(); })
      .def("to_tuple", &particles::to_tuple);

  // ------------------------------------------------------------------
  // events; __call__ returns the state code as an int, so it compares with
  // ggcmpy.tracing.common.state
  nb::class_<event>(tracing, "event");

  nb::class_<box_event, event>(tracing, "box_event")
      .def(nb::new_(
               [](nb_ndarray_type<const double> lower,
                  nb_ndarray_type<const double> upper)
               { return new box_event(to_double3(lower), to_double3(upper)); }),
           "lower"_a, "upper"_a)
      .def(
          "__call__",
          [](const box_event &self, double t, nb_ndarray_type<const double> r)
          { return static_cast<int>(self(t, to_double3(r))); }, "t"_a, "r"_a);

  nb::class_<radius_event, event>(tracing, "radius_event")
      .def(nb::new_([](double radius) { return new radius_event(radius); }),
           "radius"_a)
      .def(
          "__call__",
          [](const radius_event &self, double t,
             nb_ndarray_type<const double> r)
          { return static_cast<int>(self(t, to_double3(r))); },
          "t"_a, "r"_a);

  // ------------------------------------------------------------------
  // boris
  nb::class_<boris>(tracing, "boris")
      // boris keeps a reference to emfields, so the Python object must outlive
      // it
      .def(nb::init<const emfields &, double, double, double, double, double>(),
           "emfields"_a, "q"_a, "m"_a, "scale_B"_a = 1.0, "scale_E"_a = 1.0,
           "scale_r"_a = 1.0, nb::keep_alive<1, 2>())
      .def("__repr__", &boris::repr)
      .def(
          "push",
          [](const boris &self, particles &prts, std::optional<double> t_final,
             std::optional<int> max_steps, std::optional<double> dt_max,
             double dt_max_gyro, std::optional<int> snapshot_interval_steps,
             bool snapshot_on_equator_crossing, nb::iterable events)
          {
            // Copy each event, so the push does not depend on the Python
            // objects
            std::vector<std::unique_ptr<event>> owned;
            for (nb::handle h : events)
            {
              const event *ev = nullptr;
              if (!nb::try_cast(h, ev))
              {
                throw nb::type_error(
                    "boris.push: events must be C++ events (the *_cxx ones)");
              }
              owned.push_back(ev->clone());
            }
            return self.push(prts, t_final, max_steps, dt_max, dt_max_gyro,
                             snapshot_interval_steps,
                             snapshot_on_equator_crossing, owned);
          },
          "prts"_a, "t_final"_a = nb::none(), "max_steps"_a = nb::none(),
          "dt_max"_a = nb::none(), "dt_max_gyro"_a = 0.1,
          "snapshot_interval_steps"_a = nb::none(),
          "snapshot_on_equator_crossing"_a = false,
          "events"_a = nb::make_tuple());

  // ------------------------------------------------------------------
  // guiding_center: particle rows <-> guiding-center rows
  nb::class_<guiding_center>(tracing, "guiding_center")
      // keeps a reference to emfields, as boris does
      .def(nb::init<const emfields &, double, double, double, double, double>(),
           "emfields"_a, "q"_a, "m"_a, "scale_B"_a = 1.0, "scale_E"_a = 1.0,
           "scale_r"_a = 1.0, nb::keep_alive<1, 2>())
      .def("to_guiding_center", &guiding_center::to_guiding_center, "prts"_a)
      .def("from_guiding_center", &guiding_center::from_guiding_center,
           "gcs"_a);

  // ------------------------------------------------------------------
  // gca: guiding-center integrator
  nb::class_<gca>(tracing, "gca")
      // keeps a reference to emfields, as boris does
      .def(nb::init<const emfields &, double, double, double, double, double>(),
           "emfields"_a, "q"_a, "m"_a, "scale_B"_a = 1.0, "scale_E"_a = 1.0,
           "scale_r"_a = 1.0, nb::keep_alive<1, 2>())
      .def("__repr__", &gca::repr)
      .def(
          "push",
          [](const gca &self, particles &gcs, double t_final,
             std::optional<double> dt_max,
             std::optional<int> snapshot_interval_steps, double rtol,
             double eps_max, bool snapshot_on_equator_crossing,
             nb::iterable events)
          {
            std::vector<std::unique_ptr<event>> owned;
            for (nb::handle h : events)
            {
              const event *ev = nullptr;
              if (!nb::try_cast(h, ev))
              {
                throw nb::type_error(
                    "gca.push: events must be C++ events (the *_cxx ones)");
              }
              owned.push_back(ev->clone());
            }
            return self.push(gcs, t_final, dt_max, snapshot_interval_steps,
                             rtol, eps_max, snapshot_on_equator_crossing,
                             owned);
          },
          "gcs"_a, "t_final"_a, "dt_max"_a = nb::none(),
          "snapshot_interval_steps"_a = nb::none(), "rtol"_a = 1e-8,
          "eps_max"_a = 0.1, "snapshot_on_equator_crossing"_a = false,
          "events"_a = nb::make_tuple());

  // ------------------------------------------------------------------
  // tracer: particles and guiding centers, switching between the two
  nb::class_<tracer>(tracing, "tracer")
      // keeps a reference to emfields, as boris does
      .def(nb::init<const emfields &, double, double, double, double, double>(),
           "emfields"_a, "q"_a, "m"_a, "scale_B"_a = 1.0, "scale_E"_a = 1.0,
           "scale_r"_a = 1.0, nb::keep_alive<1, 2>())
      .def("__repr__", &tracer::repr)
      .def(
          "push",
          [](const tracer &self, particles &prts, double t_final,
             std::optional<double> dt_max, double dt_max_gyro, double rtol,
             double eps_max, double eps_enter, int handoff_every_steps,
             double min_dwell_gyro, std::optional<int> snapshot_interval_steps,
             bool snapshot_on_equator_crossing, bool snapshot_on_handoff,
             nb::iterable events)
          {
            tracer_params p;
            p.dt_max = dt_max;
            p.dt_max_gyro = dt_max_gyro;
            p.rtol = rtol;
            p.eps_max = eps_max;
            p.eps_enter = eps_enter;
            p.handoff_every_steps = handoff_every_steps;
            p.min_dwell_gyro = min_dwell_gyro;
            p.snapshot_interval_steps = snapshot_interval_steps;
            p.snapshot_on_equator_crossing = snapshot_on_equator_crossing;
            p.snapshot_on_handoff = snapshot_on_handoff;
            std::vector<std::unique_ptr<event>> owned;
            for (nb::handle h : events)
            {
              const event *ev = nullptr;
              if (!nb::try_cast(h, ev))
              {
                throw nb::type_error(
                    "tracer.push: events must be C++ events (the *_cxx ones)");
              }
              owned.push_back(ev->clone());
            }
            return self.push(prts, t_final, p, owned);
          },
          "prts"_a, "t_final"_a, "dt_max"_a = nb::none(), "dt_max_gyro"_a = 0.1,
          "rtol"_a = 1e-8, "eps_max"_a = 0.1, "eps_enter"_a = 0.01,
          "handoff_every_steps"_a = 10, "min_dwell_gyro"_a = 5.0,
          "snapshot_interval_steps"_a = nb::none(),
          "snapshot_on_equator_crossing"_a = false,
          "snapshot_on_handoff"_a = false, "events"_a = nb::make_tuple());
}
