if (BUILD_OMP AND APPLE)
    message(FATAL_ERROR
        "Can not enable both BUILD_OMP and PGK_ML-METATOMIC on Apple systems, "
        "since this results in two different versions of the OpenMP library (one "
        "from the system and one from Torch) being linked to the final "
        "executable, which then crashes"
    )
endif()

################ definition of metatensor and metatomic targets ################

set(METATENSOR_CORE_VERSION "0.2.4")
set(METATENSOR_CORE_SHA256 "e38d749567a5779ffdfe48c3bf2cd7e5b7ea118ae378b6313d27335e7b86844f")

set(METATOMIC_VERSION "0.1.0")
set(METATOMIC_COMMIT "TODO")
set(METATOMIC_SHA256 "TODO")

set(DOWNLOAD_METATENSOR_DEFAULT ON)
find_package(metatensor ${METATENSOR_CORE_VERSION} QUIET)
if (metatensor_FOUND)
    set(DOWNLOAD_METATENSOR_DEFAULT OFF)
endif()

set(DOWNLOAD_METATOMIC_DEFAULT ON)
find_package(metatomic ${METATOMIC_VERSION} QUIET)
if (metatomic_FOUND)
    set(DOWNLOAD_METATOMIC_DEFAULT OFF)
endif()


option(DOWNLOAD_METATENSOR "Download metatensor package instead of using an already installed one" ${DOWNLOAD_METATENSOR_DEFAULT})
option(DOWNLOAD_METATOMIC "Download metatomic package instead of using an already installed one" ${DOWNLOAD_METATOMIC_DEFAULT})

if (DOWNLOAD_METATENSOR)
    include(FetchContent)

    set(URL_BASE "https://github.com/metatensor/metatensor/releases/download")
    FetchContent_Declare(metatensor
        URL ${URL_BASE}/metatensor-core-v${METATENSOR_CORE_VERSION}/metatensor-core-cxx-${METATENSOR_CORE_VERSION}.tar.gz
        URL_HASH SHA256=${METATENSOR_CORE_SHA256}
    )

    message(STATUS "Fetching metatensor v${METATENSOR_CORE_VERSION} from github")
    FetchContent_MakeAvailable(metatensor)
else()
    # make sure to fail the configuration if cmake can not find metatensor
    find_package(metatensor ${METATENSOR_CORE_VERSION} REQUIRED)
endif()

if (DOWNLOAD_METATOMIC)
    include(FetchContent)

    # TODO
    message(FATAL_ERROR "install metatomic-core manually")
    #message(STATUS "Fetching metatomic commit ${METATOMIC_COMMIT} from github")
    FetchContent_MakeAvailable(metatomic)
else()
    # make sure to fail the configuration if cmake can not find metatomic
    find_package(metatomic ${METATOMIC_VERSION} REQUIRED)
endif()


################ lammps target modifications ################

target_link_libraries(lammps PUBLIC metatomic metatensor)

# metatomic headers need nlohmann/json.hpp
# This needs to be found before the (renamed) copy bundled with LAMMPS
target_include_directories(lammps BEFORE PRIVATE
    $<TARGET_PROPERTY:${METATOMIC_NLOHMANN_JSON_LIBRARY},INTERFACE_INCLUDE_DIRECTORIES>
)
