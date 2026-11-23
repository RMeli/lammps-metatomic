if (BUILD_OMP AND APPLE)
    message(FATAL_ERROR
        "Can not enable both BUILD_OMP and PGK_ML-METATOMIC on Apple systems, "
        "since this results in two different versions of the OpenMP library (one "
        "from the system and one from Torch) being linked to the final "
        "executable, which then crashes"
    )
endif()

################ definition of metatensor and metatomic targets ################

set(METATENSOR_CORE_VERSION "0.2.3")
set(METATENSOR_CORE_SHA256 "61e9f894c7591c81b8aa4794fc48ee0be07264881cc2642bae31654f7da65331")

set(METATENSOR_TORCH_VERSION "0.10.0")
set(METATENSOR_TORCH_SHA256 "a0a25e061ae4fbf2a563e9fcceed68ac79b4d857e4c9803a1614d301dc3fdfcd")

set(METATOMIC_VERSION "0.0.0")
set(METATOMIC_SHA256 "2fa4c94144164168834a90ff195ed7d788959c9d9ffd3ea4a85e2f470925c708") # TODO

set(DOWNLOAD_METATENSOR_DEFAULT ON)
find_package(metatensor_torch ${METATENSOR_TORCH_VERSION} QUIET)
if (metatensor_torch_FOUND)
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

    FetchContent_Declare(metatensor-torch
        URL ${URL_BASE}/metatensor-torch-v${METATENSOR_TORCH_VERSION}/metatensor-torch-cxx-${METATENSOR_TORCH_VERSION}.tar.gz
        URL_HASH SHA256=${METATENSOR_TORCH_SHA256}
    )

    message(STATUS "Fetching metatensor-torch v${METATENSOR_TORCH_VERSION} from github")
    FetchContent_MakeAvailable(metatensor-torch)
else()
    # make sure to fail the configuration if cmake can not find metatensor-torch
    find_package(metatensor_torch ${METATENSOR_TORCH_VERSION} REQUIRED)
endif()

if (DOWNLOAD_METATOMIC)
    include(FetchContent)

    set(URL_BASE "https://github.com/metatensor/metatomic/releases/download")
    FetchContent_Declare(metatomic
        URL ${URL_BASE}/metatomic-v${METATOMIC_VERSION}/metatomic-cxx-${METATOMIC_VERSION}.tar.gz
        URL_HASH SHA256=${METATOMIC_SHA256}
    )

    message(STATUS "Fetching metatomic v${METATOMIC_VERSION} from github")
    FetchContent_MakeAvailable(metatomic)
else()
    # make sure to fail the configuration if cmake can not find metatomic
    find_package(metatomic ${METATOMIC_VERSION} REQUIRED)
endif()


################ lammps target modifications ################

target_link_libraries(lammps PUBLIC metatomic metatensor_torch)
