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

# carquet is not on conda-forge, so it is fetched and built as a static lib.
# The CLI and the dev targets are off; zstd/zlib/lz4 come from the pixi env, so
# carquet's own FetchContent fallbacks for them never trigger.
include(FetchContent)
set(CARQUET_BUILD_CLI OFF)
set(CARQUET_BUILD_DEV OFF)
set(CARQUET_BUILD_SHARED OFF)
FetchContent_Declare(
  carquet
  GIT_REPOSITORY https://github.com/Vitruves/carquet.git
  GIT_TAG v0.7.0
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(carquet)
# bpe is a shared python module, so everything linked into it needs PIC
set_property(TARGET carquet PROPERTY POSITION_INDEPENDENT_CODE ON)
# carquet's own CMakeLists forces -flto=auto in Release. That produces slim LTO
# objects, whose archive index carries only __gnu_lto_slim, so linking the
# static lib into bpe pulls in no symbols at all and the module fails to import
# on every carquet call. Appended after CMAKE_C_FLAGS_RELEASE, so it wins.
target_compile_options(carquet PRIVATE -fno-lto)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('purelib'))"
    OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

nanobind_add_module(bpe
  STABLE_ABI
  NB_STATIC
  NB_DOMAIN ${PROJECT_NAME}
  src/bpe.cpp
)

target_link_libraries(bpe PRIVATE ctre::ctre carquet)

install(
  TARGETS bpe
  EXPORT bpeTargets
  LIBRARY DESTINATION ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${BINDIR}
)

install(DIRECTORY src/python/ DESTINATION ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME})

nanobind_add_stub(
  bpe_stub
  INSTALL_TIME
  DEPENDS bpe
  MODULE "dtok.bpe"
  PYTHON_PATH $<TARGET_FILE_DIR:bpe>
  OUTPUT ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME}/bpe.pyi
  MARKER_FILE ${PYTHON_SITE_PACKAGES}/${PROJECT_NAME}/py.typed
)
