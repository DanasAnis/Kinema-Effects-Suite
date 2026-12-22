cmake_minimum_required(VERSION 3.16)
project(KinemaOFX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BUILD_TESTS "Build Kinema end-to-end test suite" ON)

# Link only core/imgproc OpenCV modules (never videoio/highgui, avoiding FFmpeg/Qt clashes with Lightworks)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

set(OFX_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openfx/include")
set(STB_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb")

set(KINEMA_CORE_SOURCES
    src/KinemaCore.cpp
    src/KinemaMatte.cpp
    src/KinemaOptics.cpp
    src/KinemaGrading.cpp
    src/KinemaPalette.cpp
    src/KinemaColorPunch.cpp
    src/KinemaColorChecker.cpp
    src/KinemaBeauty.cpp
    src/KinemaGL.cpp
)

add_library(Kinema MODULE
    ${KINEMA_CORE_SOURCES}
    src/PluginMaskDepth.cpp
    src/PluginLensDOF.cpp
    src/PluginSubjectAccent.cpp
    src/PluginRelight3D.cpp
    src/PluginCinematicHaze.cpp
    src/PluginPalette.cpp
    src/PluginColorPunch.cpp
    src/PluginColorChecker.cpp
    src/PluginStudio.cpp
    src/PluginBeauty.cpp
    src/KinemaEntry.cpp
)

target_include_directories(Kinema PRIVATE
    "${OFX_INCLUDE_DIR}"
    "${STB_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(Kinema PRIVATE
    ${OpenCV_LIBS}
    ZLIB::ZLIB
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

target_compile_options(Kinema PRIVATE
    -O3
    -fno-math-errno
    -fno-trapping-math
    -fvisibility=hidden
    -Wall
    -Wextra
    -Wno-unused-parameter
)

set_target_properties(Kinema PROPERTIES
    PREFIX ""
    SUFFIX ".ofx"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(OFX_ARCH_DIR "Linux-x86-64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(OFX_ARCH_DIR "Linux-arm-64")
else()
    set(OFX_ARCH_DIR "Linux-${CMAKE_SYSTEM_PROCESSOR}")
endif()

set(OFX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/Kinema.ofx.bundle")

set_target_properties(Kinema PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${OFX_BUNDLE_DIR}/Contents/${OFX_ARCH_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${OFX_BUNDLE_DIR}/Contents/${OFX_ARCH_DIR}"
)

if(BUILD_TESTS)
    add_executable(test_kinema
        ${KINEMA_CORE_SOURCES}
        tests/test_kinema.cpp
    )
    target_include_directories(test_kinema PRIVATE
        "${OFX_INCLUDE_DIR}"
        "${STB_INCLUDE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(test_kinema PRIVATE
        ${OpenCV_LIBS}
        ZLIB::ZLIB
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_kinema PRIVATE
        -O3
        -fno-math-errno
        -fno-trapping-math
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
endif()
