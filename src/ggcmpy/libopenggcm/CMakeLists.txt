# optional: without it the particle pushes are serial
find_package(OpenMP COMPONENTS CXX)

add_subdirectory(src)
add_subdirectory(tests)
add_subdirectory(nanobind)
