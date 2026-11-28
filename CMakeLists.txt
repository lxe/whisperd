cmake_minimum_required(VERSION 3.20)
project(whisperd LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Allow older upstream CMakeLists (e.g. fdk-aac v2.0.3) to configure cleanly under CMake 4.x.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "" FORCE)

set(WHISPERD_VERSION "0.1.4")
set(WHISPERD_BACKEND "cpu" CACHE STRING "Accelerator backend: cpu, cuda, vulkan, metal")
set(WHISPERD_WHISPER_TAG "v1.9.6" CACHE STRING "Pinned ggml-org/whisper.cpp git tag")
set(WHISPERD_HTTPLIB_TAG "v0.18.3" CACHE STRING "Pinned yhirose/cpp-httplib git tag")
set(WHISPERD_FDKAAC_TAG "v2.0.3" CACHE STRING "Pinned mstorsjo/fdk-aac git tag")
set(WHISPERD_MINIMP4_REV "741a704744895416258daef4a789965c528130c2" CACHE STRING "Pinned lieff/minimp4 commit")
option(WHISPERD_PORTABLE "Disable -march=native for distributable prebuilt binaries" OFF)

# Static link libwhisper + libggml + fdk-aac into one lean executable, without static cuBLAS bloat.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)

if(WHISPERD_PORTABLE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
endif()

if(SH_BACKEND)
  set(WHISPERD_BACKEND "${SH_BACKEND}")
endif()

if(WHISPERD_BACKEND STREQUAL "cuda")
  set(GGML_CUDA ON CACHE BOOL "" FORCE)
  set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
  set(GGML_METAL OFF CACHE BOOL "" FORCE)
elseif(WHISPERD_BACKEND STREQUAL "vulkan")
  set(GGML_VULKAN ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_METAL OFF CACHE BOOL "" FORCE)
elseif(WHISPERD_BACKEND STREQUAL "metal")
  set(GGML_METAL ON CACHE BOOL "" FORCE)
  set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
else()
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
  set(GGML_METAL OFF CACHE BOOL "" FORCE)
endif()

# Plain loopback HTTP only — keep zero OpenSSL/Brotli/Zlib/Zstd runtime dependencies.
set(HTTPLIB_COMPILE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
set(HTTPLIB_TEST OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)

include(FetchContent)

FetchContent_Declare(
  whisper_cpp
  GIT_REPOSITORY https://github.com/ggml-org/whisper.cpp.git
  GIT_TAG ${WHISPERD_WHISPER_TAG}
  GIT_SHALLOW TRUE
  PATCH_COMMAND ${CMAKE_COMMAND} -DWHISPER_SRC_FILE=<SOURCE_DIR>/src/whisper.cpp -P ${CMAKE_CURRENT_SOURCE_DIR}/scripts/patch-whisper.cmake
)

FetchContent_Declare(
  cpp_httplib
  GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
  GIT_TAG ${WHISPERD_HTTPLIB_TAG}
  GIT_SHALLOW TRUE
)

FetchContent_Declare(
  fdk_aac
  GIT_REPOSITORY https://github.com/mstorsjo/fdk-aac.git
  GIT_TAG ${WHISPERD_FDKAAC_TAG}
  GIT_SHALLOW TRUE
)

FetchContent_Declare(
  minimp4
  GIT_REPOSITORY https://github.com/lieff/minimp4.git
  GIT_TAG ${WHISPERD_MINIMP4_REV}
)

FetchContent_MakeAvailable(whisper_cpp cpp_httplib fdk_aac)
FetchContent_Populate(minimp4)

# Also ensure existing incremental build trees get the idempotent double-encode patch.
execute_process(
  COMMAND ${CMAKE_COMMAND} -DWHISPER_SRC_FILE=${whisper_cpp_SOURCE_DIR}/src/whisper.cpp -P ${CMAKE_CURRENT_SOURCE_DIR}/scripts/patch-whisper.cmake
)

add_executable(whisperd src/main.cpp)
target_include_directories(whisperd PRIVATE "${minimp4_SOURCE_DIR}")
target_link_libraries(whisperd PRIVATE whisper httplib::httplib FDK-AAC::fdk-aac)

if(UNIX AND NOT APPLE)
  find_package(Threads REQUIRED)
  target_link_libraries(whisperd PRIVATE Threads::Threads)
  # Resolve bundled CUDA runtime .so files placed beside whisperd without requiring LD_LIBRARY_PATH.
  set_target_properties(whisperd PROPERTIES
    BUILD_RPATH "$ORIGIN:$ORIGIN/lib"
    INSTALL_RPATH "$ORIGIN:$ORIGIN/lib"
    BUILD_WITH_INSTALL_RPATH TRUE
  )
elseif(APPLE)
  set_target_properties(whisperd PROPERTIES
    BUILD_RPATH "@executable_path;@executable_path/lib"
    INSTALL_RPATH "@executable_path;@executable_path/lib"
    BUILD_WITH_INSTALL_RPATH TRUE
  )
elseif(WIN32)
  target_link_libraries(whisperd PRIVATE ws2_32)
endif()

target_compile_definitions(whisperd PRIVATE
  WHISPERD_VERSION="${WHISPERD_VERSION}"
  WHISPERD_BACKEND="${WHISPERD_BACKEND}"
  WHISPERD_WHISPER_VERSION="${WHISPERD_WHISPER_TAG}"
)
