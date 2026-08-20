cmake_minimum_required(VERSION 3.28)
project(dtok)

find_package(Python 3.14 COMPONENTS Interpreter Development.Module REQUIRED) 

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE 
  OUTPUT_VARIABLE nanobind_ROOT
) 
find_package(nanobind CONFIG REQUIRED)
find_package(ctre CONFIG REQUIRED)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('purelib'))"
    OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

nanobind_add_module(lib
  STABLE_ABI
  NB_STATIC
  NB_DOMAIN ${PROJECT_NAME}
  src/lib.cpp
  src/bpe.cpp
)

target_link_libraries(lib PRIVATE ctre::ctre)

install( 
  TARGETS lib
  EXPORT libTargets
  LIBRARY DESTINATION ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${BINDIR}
)

install(DIRECTORY src/python/ DESTINATION ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME})

nanobind_add_stub(
  lib_stub
  INSTALL_TIME
  DEPENDS lib
  MODULE "dtok.lib"
  PYTHON_PATH $<TARGET_FILE_DIR:lib>
  OUTPUT ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME}/lib.pyi
  MARKER_FILE ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME}/py.typed
)
