cmake_minimum_required(VERSION 3.10)

project(ONNXInferenceEngineDemo VERSION 1.0)

# set the C++ standard to C++ 20
set(CMAKE_CXX_STANDARD 20)
set(CXX_STANDARD_REQUIRED true)
if (MSVC)
  add_definitions("/Zc:__cplusplus" -DUNICODE=1)
endif()
include_directories("${CMAKE_SOURCE_DIR}")
# 设置输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

set(
  SOURCES
  ONNXInferenceEngine.h
  ONNXInferenceEngine.cpp
  main.cpp
)

add_executable(
  ONNXInferenceEngineDemo
  ${SOURCES}
)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime/include)

# Link ONNX Runtime
target_link_libraries(ONNXInferenceEngineDemo ${OpenCV_LIBS} ${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime/lib/onnxruntime.lib)

# 如果运行时需要链接的dll动态库，同时需要把这些dll动态库拷贝到exe同级目录下
# 需要把lib文件拷贝到.sln文件所在目录下（也就是cmake的build目录下）
if(WIN32)
    add_custom_command(TARGET ONNXInferenceEngineDemo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:ONNXInferenceEngineDemo> $<TARGET_FILE_DIR:ONNXInferenceEngineDemo>
        COMMAND_EXPAND_LISTS
        COMMENT "Copying runtime DLLs if changed..."
    )

    set(ONNX_DLL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime/lib")
    add_custom_command(TARGET ONNXInferenceEngineDemo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime.dll"
            "${ONNX_DLL_DIR}/onnxruntime_providers_shared.dll"
            "$<TARGET_FILE_DIR:ONNXInferenceEngineDemo>/"
        COMMENT "Checking and copying ONNX DLLs..."
    )
endif()