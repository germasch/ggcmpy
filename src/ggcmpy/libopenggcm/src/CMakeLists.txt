add_library(openggcm emfields.cxx)

target_include_directories(
  openggcm PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
                  $<INSTALL_INTERFACE:include>)
target_link_libraries(openggcm PUBLIC xtensor)
if(OpenMP_CXX_FOUND)
  target_link_libraries(openggcm PUBLIC OpenMP::OpenMP_CXX)
endif()
