cmake_minimum_required(VERSION 3.10)
project(YoloLiveSeg)

set(CMAKE_CXX_STANDARD 17)

# Informative Message
message(STATUS "Searching for OpenCV...")

# Setup OpenCV Directory if provided via command line -DOpenCV_DIR="C:/..."
# Otherwise CMake searches standard paths.

find_package(OpenCV REQUIRED)

if(OpenCV_FOUND)
    message(STATUS "✅ OpenCV Found: ${OpenCV_DIR}")
    message(STATUS "   Includes: ${OpenCV_INCLUDE_DIRS}")
    message(STATUS "   Libs: ${OpenCV_LIBS}")
    include_directories(${OpenCV_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "❌ OpenCV NOT FOUND. Please specify -DOpenCV_DIR='path/to/opencv/build' in your cmake command.")
endif()

# Include Source Directory
include_directories(src)

# Source Files
set(SOURCES
    src/main.cpp
    src/YoloSeg.cpp
    src/Camera.cpp
)

# Executable
add_executable(YoloLiveSeg ${SOURCES})

# Link OpenCV
target_link_libraries(YoloLiveSeg ${OpenCV_LIBS})

# Optimize local windows build properties
if(MSVC)
    # Enable multi-processor compilation
    target_compile_options(YoloLiveSeg PRIVATE /MP)
endif()
