cmake_minimum_required(VERSION 3.15)
project(surfaces)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED NO_MODULE)

add_executable(surface main.cpp)
target_link_libraries(surface Eigen3::Eigen)