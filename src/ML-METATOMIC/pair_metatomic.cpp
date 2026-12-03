/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS Development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Guillaume Fraux <guillaume.fraux@epfl.ch>
                         Rocco Meli <rocco.meli@cscs.ch>
------------------------------------------------------------------------- */
#include "pair_metatomic.h"
#include "metatomic_types.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neighbor.h"
#include "update.h"
#include "comm.h"
#include "domain.h"

#include "neigh_list.h"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <metatomic/model.hpp>
#include <metatensor.hpp>

#include "metatomic_system.h"
#include "metatomic_timer.h"
#include "metatomic_quantities.h"

using namespace LAMMPS_NS;

// Keyword recognized by "pair_style metatomic"
// Used for parsing options (as key-value pairs)
static bool is_pair_style_metatomic_keyword(const char* word) {
    static const char* keywords[] = {
        "check_consistency", "non_conservative", "extensions", "device",
        "scale", "uncertainty_threshold", "variant", "variant/energy",
        "variant/energy_uncertainty", "variant/non_conservative_force",
        "variant/non_conservative_stress", "options"
    };
    for (const auto& keyword: keywords) {
        if (strcmp(word, keyword) == 0) return true;
    }
    return false;
}

static std::optional<std::string> normalize_variant(const char* variant_string) {
    if (variant_string == nullptr) {
        return std::nullopt;
    } else if (strcmp(variant_string, "off") == 0) {
        return std::nullopt;
    } else {
        return std::string(variant_string);
    }
}

static double compute_volume(Domain* domain) {
    // from Thermo::compute_vol
    if (domain->dimension == 3) {
        return domain->xprd * domain->yprd * domain->zprd;
    } else {
        return domain->xprd * domain->yprd;
    }
}

// Resolve the output key matching `name` or `name/variant` among the
// model's outputs.
// TODO RM: Move to metatomic?
static std::string pick_output(
    const std::string& name,
    const std::vector<metatomic::Quantity>& outputs,
    const std::optional<std::string>& variant
) {
    auto full_name = name;
    if (variant.has_value() && !variant->empty()) {
        full_name += "/" + variant.value();
    }

    for (const auto& output: outputs) {
        if (output.name() == full_name) {
            return output.name();
        }
    }

    // no match: build the list of available variants for the error message
    std::string available;
    for (const auto& output: outputs) {
        if (output.name().rfind(name + "/", 0) == 0) {
            if (!available.empty()) {
                available += ", ";
            }
            available += output.name();
        }
    }

    throw std::runtime_error(
        "no output named '" + full_name + "' in this model"
        + (available.empty() ? "" : " (available: " + available + ")")
    );
}

// Check if the model declares an output with the given name and sample kind
static bool has_output(
    const std::vector<metatomic::Quantity>& outputs,
    const std::string& name,
    metatomic::SampleKind sample_kind
) {
    return std::any_of(outputs.begin(), outputs.end(), [&](const metatomic::Quantity& q) {
        return q.name() == name && q.sample_kind() == sample_kind;
    });
}

// Check if the model declares a gradient for the output with the given name and sample kind
static bool has_gradient(
    const std::vector<metatomic::Quantity>& outputs,
    const std::string& name,
    metatomic::SampleKind sample_kind,
    metatomic::Gradients gradient
) {
    return std::any_of(outputs.begin(), outputs.end(), [&](const metatomic::Quantity& q) {
        return q.name() == name && q.sample_kind() == sample_kind
            && std::find(q.gradients().begin(), q.gradients().end(), gradient) != q.gradients().end();
    });
}

// Copy values of a block to a vector of doubles, checking that the model
// returned `expected` values for the quantity `name`
static std::vector<double> block_values(
    Error* error,
    metatensor::TensorBlock& block,
    bool is_float32,
    size_t expected,
    const std::string& name
) {
    auto copy = [&](const auto& array) {
        if (!array.is_contiguous()) {
            error->one(FLERR, "the model returned a non-contiguous array for '{}'", name);
        }
        size_t count = 1;
        for (auto extent: array.shape()) {
            count *= extent;
        }
        if (count != expected) {
            error->one(FLERR, "the model returned {} values for '{}', expected {}", count, name, expected);
        }
        return std::vector<double>(array.data(), array.data() + count);
    };

    return is_float32 ? copy(block.values<float>()) : copy(block.values<double>());
}

// Get the atoms for all samples of a block, checking that they are all
// between 0 and `n_atoms`
static std::vector<int32_t> block_atoms(
    Error* error,
    const metatensor::Labels& samples,
    size_t n_atoms,
    const std::string& name
) {
    const auto values = samples.values_cpu();
    const auto size = samples.size();

    auto atoms = std::vector<int32_t>(samples.count());
    for (size_t i=0; i<atoms.size(); i++) {
        atoms[i] = values.data()[i * size + size - 1];
        if (atoms[i] < 0 || static_cast<size_t>(atoms[i]) >= n_atoms) {
            error->one(FLERR, "the model returned an invalid atom index {} for '{}'", atoms[i], name);
        }
    }
    return atoms;
}

PairMetatomic::PairMetatomic(LAMMPS *lmp):
    Pair(lmp),
    mta_data(nullptr),
    type_mapping(nullptr),
    system_adaptor(nullptr),
    scale(1.0)
{
    if (strcmp(update->unit_style, "lj") == 0) {
        error->all(FLERR, "unsupported units '{}' for pair metatomic", update->unit_style);
    }
    this->length_unit = metatomic_unit_map.at("position").at(update->unit_style);
    this->energy_unit = metatomic_unit_map.at("energy").at(update->unit_style);

    // we might not be running a pure pair potential,
    // so we can not compute virial as fdotr
    this->no_virial_fdotr_compute = 1;

    // settings for metatomic pair style
    this->single_enable = 0;
    this->restartinfo = 0;
    this->one_coeff = 1;
    this->manybody_flag = 1;
}

PairMetatomic::~PairMetatomic() {
    delete this->mta_data;

    if (allocated) {
        memory->destroy(setflag);
        memory->destroy(cutsq);
        memory->destroy(type_mapping);
    }
}

// called when finding `pair_style metatomic` in the input
void PairMetatomic::settings(int argc, char ** argv) {
    if (argc == 0) {
        utils::missing_cmd_args(FLERR, "pair_style metatomic", error);
    }

    // pair_style can be used more than once, always start from the defaults
    delete this->mta_data;
    this->mta_data = new PairMetatomicData(this->length_unit);
    // use a default uncertainty threshold of 100 meV/atom
    this->mta_data->uncertainty_threshold = 0.1 * metatomic::unit_conversion_factor("eV", energy_unit);
    this->scale = 1.0;

    const char* model_path = argv[0];
    const char* extensions_directory = nullptr;
    const char* requested_device = nullptr;
    auto model_options = std::map<std::string, std::string>();
    bool do_uncertainty = true;
    const char* variant = nullptr;
    const char* variant_energy = nullptr;
    const char* variant_energy_uq = nullptr;
    const char* variant_nc_forces = nullptr;
    const char* variant_nc_stress = nullptr;
    for (int i=1; i<argc; i++) {
        if (strcmp(argv[i], "check_consistency") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic check_consistency", error);
            } else if (strcmp(argv[i + 1], "on") == 0) {
                mta_data->check_consistency = true;
            } else if (strcmp(argv[i + 1], "off") == 0) {
                mta_data->check_consistency = false;
            } else {
                error->all(FLERR, i + 2, "expected <on/off> after 'check_consistency' in pair_style metatomic, got '{}'", argv[i + 1]);
            }

            i += 1;
        } else if (strcmp(argv[i], "non_conservative") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic non_conservative", error);
            } else if (strcmp(argv[i + 1], "on") == 0) {
                mta_data->non_conservative = PairMetatomicData::NonConservativeMode::ON;
            } else if (strcmp(argv[i + 1], "off") == 0) {
                mta_data->non_conservative = PairMetatomicData::NonConservativeMode::OFF;
            } else if (strcmp(argv[i + 1], "forces") == 0) {
                mta_data->non_conservative = PairMetatomicData::NonConservativeMode::FORCES;
            } else if (strcmp(argv[i + 1], "stress") == 0) {
                mta_data->non_conservative = PairMetatomicData::NonConservativeMode::STRESS;
            } else {
                error->all(FLERR, i + 2, "expected <on/off/forces/stress> after 'non_conservative' in pair_style metatomic, got '{}'", argv[i + 1]);
            }

            i += 1;
        } else if (strcmp(argv[i], "extensions") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic extensions", error);
            }
            extensions_directory = argv[i + 1];
            i += 1;
        } else if (strcmp(argv[i], "device") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic device", error);
            }
            requested_device = argv[i + 1];
            i += 1;
        } else if (strcmp(argv[i], "scale") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic scale", error);
            }
            this->scale = utils::numeric(FLERR, argv[i + 1], false, lmp);
            i += 1;
        } else if (strcmp(argv[i], "uncertainty_threshold") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic uncertainty_threshold", error);
            } else if (strcmp(argv[i + 1], "off") == 0) {
                do_uncertainty = false;
            } else {
                mta_data->uncertainty_threshold = utils::numeric(FLERR, argv[i + 1], false, lmp);
            }

            if (mta_data->uncertainty_threshold <= 0) {
                error->all(FLERR, i + 2, "'uncertainty_threshold' in pair_style metatomic must be positive");
            }
            i += 1;
        } else if (strcmp(argv[i], "variant") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic variant", error);
            }
            variant = argv[i + 1];
            i += 1;
        } else if (strcmp(argv[i], "variant/energy") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic variant/energy", error);
            }
            variant_energy = argv[i + 1];
            i += 1;
        } else if (strcmp(argv[i], "variant/energy_uncertainty") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic variant/energy_uncertainty", error);
            }
            variant_energy_uq = argv[i + 1];
            i += 1;
        } else if (strcmp(argv[i], "variant/non_conservative_force") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic variant/non_conservative_force", error);
            }
            variant_nc_forces = argv[i + 1];
            i += 1;
        } else if (strcmp(argv[i], "variant/non_conservative_stress") == 0) {
            if (i == argc - 1) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic variant/non_conservative_stress", error);
            }
            variant_nc_stress = argv[i + 1];
            i += 1;
        } else if (strcmp(argv[i], "options") == 0) {
            // parse key-alue pairs until next keyword
            i += 1;
            const int first_option = i;
            while (i < argc && !is_pair_style_metatomic_keyword(argv[i])) {
                if (i == argc - 1 || is_pair_style_metatomic_keyword(argv[i + 1])) {
                    error->all(FLERR, i + 1, "expected a value after '{}' in pair_style metatomic options", argv[i]);
                }
                model_options[argv[i]] = argv[i + 1];
                i += 2;
            }
            if (i == first_option) {
                utils::missing_cmd_args(FLERR, "pair_style metatomic options", error);
            }
            // step back to resume from the keyboard
            i -= 1;
        } else {
            error->all(FLERR, i + 1, "unexpected argument to pair_style metatomic: '{}'", argv[i]);
        }
    }

    // Load the model and get its capabilities
    mta_data->load_model(this->lmp, model_path, extensions_directory, model_options);

    const auto& outputs = mta_data->capabilities->outputs();

    // Set and resolve the variants to use
    auto v_energy = variant_energy ? normalize_variant(variant_energy) : normalize_variant(variant);
    auto v_energy_uq = variant_energy_uq ? normalize_variant(variant_energy_uq) : v_energy;
    auto v_nc_forces = variant_nc_forces ? normalize_variant(variant_nc_forces) : v_energy;
    auto v_nc_stress = variant_nc_stress ? normalize_variant(variant_nc_stress) : v_energy;

    // Handle energy variant
    try {
        mta_data->energy_key = pick_output("energy", outputs, v_energy);
    } catch (std::exception& e) {
        error->all(FLERR, "{}", e.what());
    }

    // Handle energy_uncertainty variant
    if (do_uncertainty) {
        // the user did not disable energy uncertainty, let's check if the model
        // supports it
        bool has_uncertainty = false;
        for (const auto& output: outputs) {
            if (output.name().find("energy_uncertainty") == 0) {
                has_uncertainty = true;
                break;
            }
        }

        if (has_uncertainty) {
            try {
                mta_data->energy_uq_key = pick_output("energy_uncertainty", outputs, v_energy_uq);
            } catch (std::exception& e) {
                error->all(FLERR, "{}", e.what());
            }

            // TODO: maybe if there is a global uncertainty output we should use
            // that as a fallback?
            if (comm->me == 0 && has_output(outputs, mta_data->energy_uq_key, metatomic::SampleKind::Atom)) {
                utils::logmesg(lmp,
                    "Found '{}' output, we will check for atoms with high uncertainty on the energy predictions\n",
                    mta_data->energy_uq_key
                );
            }
        }
    }

    // Handle non-conservative variants
    using NCMode = PairMetatomicData::NonConservativeMode;
    const auto nc_mode = mta_data->non_conservative;

    bool user_set_forces = (variant_nc_forces != nullptr);
    bool user_set_stress = (variant_nc_stress != nullptr);

    // Warn if the user set an explicit variant for an output that the chosen
    // mode does not use.
    if (comm->me == 0 && user_set_forces && nc_mode != NCMode::ON && nc_mode != NCMode::FORCES) {
        error->warning(FLERR,
            "'variant/non_conservative_force' was set but the current 'non_conservative' mode "
            "does not use non-conservative forces; the variant will be ignored."
        );
    }
    if (comm->me == 0 && user_set_stress && nc_mode != NCMode::ON && nc_mode != NCMode::STRESS) {
        error->warning(FLERR,
            "'variant/non_conservative_stress' was set but the current 'non_conservative' mode "
            "does not use non-conservative stress; the variant will be ignored."
        );
    }

    // Error if *both* nc-force and nc-stress were provided by user AND one is Null
    if (nc_mode == NCMode::ON && user_set_forces && user_set_stress) {
        bool forces_none = !normalize_variant(variant_nc_forces).has_value();
        bool stress_none = !normalize_variant(variant_nc_stress).has_value();
        if (forces_none != stress_none) {
            error->all(FLERR,
                "if both 'variant/non_conservative_stress' and "
                "'variant/non_conservative_force' are present with 'non_conservative on', "
                "they must either both be 'off' or both not 'off'");
        }
    }

    bool do_nc_forces = (nc_mode == NCMode::ON || nc_mode == NCMode::FORCES);
    if (do_nc_forces) {
        try {
            mta_data->nc_forces_key = pick_output("non_conservative_force", outputs, v_nc_forces);
        } catch (std::exception& e) {
            error->all(FLERR,
                "{}\nFailed to select 'non_conservative_force' output. "
                "If the model does not support non-conservative forces, use "
                "'non_conservative stress' or 'non_conservative off'. "
                "If the model provides multiple variants, select one with "
                "'variant/non_conservative_force <name>'.",
                e.what()
            );
        }

        if (!has_output(outputs, mta_data->nc_forces_key, metatomic::SampleKind::Atom)) {
            error->all(FLERR,
                "the '{}' output of the model at '{}' "
                "can not produce per-atom output, we can not enable non_conservative simulations",
                mta_data->nc_forces_key, model_path
            );
        }
    }

    bool do_nc_stress = (nc_mode == NCMode::ON || nc_mode == NCMode::STRESS);
    if (do_nc_stress) {
        try {
            mta_data->nc_stress_key = pick_output("non_conservative_stress", outputs, v_nc_stress);
        } catch (std::exception& e) {
            error->all(FLERR,
                "{}\nFailed to select 'non_conservative_stress' output. "
                "If the model does not support non-conservative stress, use "
                "'non_conservative forces' or 'non_conservative off'. "
                "If the model provides multiple variants, select one with "
                "'variant/non_conservative_stress <name>'.",
                e.what()
            );
        }

        if (!has_output(outputs, mta_data->nc_stress_key, metatomic::SampleKind::System)) {
            error->all(FLERR,
                "the '{}' output of the model at '{}' "
                "can not produce per-system output, we can not enable non_conservative simulations",
                mta_data->nc_stress_key, model_path
            );
        }
    }

    // The 'device' keyword only checks that the model supports this device, it
    // does not select where the model runs: LAMMPS gives it data on the CPU,
    // and moving this data to/from a GPU is up to the model.
    mta_data->check_requested_device(lmp, requested_device, "pair_style metatomic");
}

void PairMetatomic::allocate() {
    allocated = 1;

    // setflags stores whether the coeff for a given pair of atom types are known
    setflag = memory->create(
        setflag,
        atom->ntypes + 1,
        atom->ntypes + 1,
        "pair:setflag"
    );

    for (int i = 1; i <= atom->ntypes; i++) {
        for (int j = i; j <= atom->ntypes; j++) {
            setflag[i][j] = 0;
        }
    }

    // cutsq stores the squared cutoff for each pair
    cutsq = memory->create(
        cutsq,
        atom->ntypes + 1,
        atom->ntypes + 1,
        "pair:cutsq"
    );

    // lammps_types_to_species stores the mapping from lammps atom types to
    // the metatomic model species
    type_mapping = memory->create(
        type_mapping,
        atom->ntypes + 1,
        "PairMetatomic:type_mapping"
    );

    for (int i = 1; i <= atom->ntypes; i++) {
        type_mapping[i] = -1;
    }
}

double PairMetatomic::init_one(int, int) {
    return mta_data->max_cutoff;
}

// called on pair_coeff
void PairMetatomic::coeff(int argc, char ** argv) {
    if (argc < 3 || strcmp(argv[0], "*") != 0 || strcmp(argv[1], "*") != 0) {
        error->all(FLERR, "invalid pair_coeff, expected `pair_coeff * * <list of types>`");
    }

    if (atom->ntypes != argc - 2) {
        error->all(FLERR,
            "invalid pair_coeff, expected `pair_coeff * * <list of types>` with {} types",
            atom->ntypes
        );
    }

    if (!allocated) {
        allocate();
    }

    for (int lammps_type=1; lammps_type<argc - 1; lammps_type++) {
        int type = utils::inumeric(FLERR, argv[lammps_type + 1], false, lmp);
        type_mapping[lammps_type] = type;
    }

    // mark all pairs coeffs as known
    for (int i = 1; i <= atom->ntypes; i++) {
        for (int j = 1; j <= atom->ntypes; j++) {
            setflag[i][j] = 1;
            setflag[j][i] = 1;
        }
    }
}

// called when the run starts
void PairMetatomic::init_style() {
    using NCMode = PairMetatomicData::NonConservativeMode;
    const auto nc_mode = mta_data->non_conservative;

    // Require newton pair on since we need to communicate forces accumulated on
    // ghost atoms to neighboring domains. These forces contributions come from
    // gradient of a local descriptor w.r.t. domain ghosts (periodic images
    // ghosts are handled separately).
    if (force->newton_pair != 1) {
        error->all(FLERR, "Pair style metatomic requires newton pair on");
    }

    // atom IDs are used to identify the periodic images of the local atoms
    if (atom->tag_enable == 0) {
        error->all(FLERR, "Pair style metatomic requires atom IDs");
    }

    // the model also needs the velocities of ghost atoms if it uses velocities
    // or momenta as inputs
    const auto inputs = mta_data->collect_requested_inputs(mta_data->capabilities->outputs());
    for (const auto& [name, _]: inputs) {
        // the name can include a variant, as in "velocity/variant"
        const auto quantity = name.substr(0, name.find('/'));
        if ((quantity == "velocity" || quantity == "momentum") && !comm->ghost_velocity) {
            error->all(FLERR,
                "Pair style metatomic requires 'comm_modify vel yes' since the model uses '{}'",
                name
            );
        }
    }

    // check that the model knows all the atom types used in the simulation
    const auto& atomic_types = mta_data->capabilities->atomic_types();
    for (int i = 1; i <= atom->ntypes; i++) {
        if (std::find(atomic_types.begin(), atomic_types.end(), type_mapping[i]) == atomic_types.end()) {
            error->all(FLERR,
                "pair_coeff maps LAMMPS atom type {} to type {}, "
                "which is not supported by the model at '{}'",
                i, type_mapping[i], mta_data->model_path
            );
        }
    }

    // get the model's interaction range
    mta_data->resolve_max_cutoff(lmp);

    if (!std::isfinite(mta_data->max_cutoff)) {
        error->all(FLERR,
            "the largest cutoff of this model is infinite, "
            "we can't compute the corresponding neighbor list"
        );
    }

    // create system adaptor
    auto options = MetatomicSystemOptions{
        this->type_mapping,
        mta_data->max_cutoff,
        mta_data->check_consistency,
        nc_mode != NCMode::ON,  // autograd needed for OFF/FORCES/STRESS
    };
    this->system_adaptor = std::make_unique<MetatomicSystemAdaptor>(lmp, options);

    // We ask LAMMPS for a full neighbor lists because we need to know about
    // ALL pairs, even if options->full_list() is false. We will then filter
    // the pairs to only include each pair once where needed.
    auto request = neighbor->add_request(this, NeighConst::REQ_FULL | NeighConst::REQ_GHOST);
    this->system_adaptor->configure_neighbor_lists(request, mta_data, "pair metatomic");
}

void PairMetatomic::init_list(int id, NeighList *ptr) {
    this->mta_list = ptr;
}

void PairMetatomic::compute(int eflag, int vflag) {
    using NCMode = PairMetatomicData::NonConservativeMode;
    const auto nc_mode = mta_data->non_conservative;

    if (std::getenv("LAMMPS_METATOMIC_PROFILE") != nullptr) {
        MetatomicTimer::enable(true);
    } else {
        MetatomicTimer::enable(false);
    }

    auto _ = MetatomicTimer("PairMetatomic::compute");

    ev_init(eflag, vflag);

    if (vflag_atom) {
        error->all(FLERR, "per atom virial is not implemented");
    }

    // we need an energy output if the energy was explicitly requested (through
    // `eflag_either`), or when running in standard/conservative mode, because
    // we'll get the forces and stress as the gradient of the energy.
    auto need_energy_gradient = (nc_mode == NCMode::OFF
                              || nc_mode == NCMode::STRESS
                              || (nc_mode == NCMode::FORCES && vflag_global));

    auto do_nc_forces = nc_mode == NCMode::ON || nc_mode == NCMode::FORCES;
    auto do_nc_stress = nc_mode == NCMode::ON || nc_mode == NCMode::STRESS;

    // build the list of outputs to request from the model
    // Quantities are unmutable
    auto make_output = [](const std::string& name, const std::string& unit, metatomic::SampleKind kind) {
        return metatomic::Quantity::builder().name(name).unit(unit).sample_kind(kind).build();
    };

    auto requested_outputs = std::vector<metatomic::Quantity>();

    // total energy of the system, and its gradients
    if (eflag_global || need_energy_gradient) {
        auto kind = metatomic::SampleKind::System;
        auto builder = metatomic::Quantity::builder()
            .name(mta_data->energy_key)
            .unit(this->energy_unit)
            .sample_kind(kind);

        // `metatomic::execute_model` only checks that the model supports the
        // gradients with `check_consistency`, otherwise the model fails with its own error
        auto add_gradient = [&](metatomic::Gradients gradient, const char* name, const char* needed_for) {
            if (!has_gradient(mta_data->capabilities->outputs(), mta_data->energy_key, kind, gradient)) {
                error->all(FLERR,
                    "the model at '{}' can not compute explicit gradients of '{}' with respect to {}, "
                    "which are needed to compute {}; consider using the 'non_conservative' "
                    "option of pair_style metatomic",
                    mta_data->model_path, mta_data->energy_key, name, needed_for
                );
            }
            builder.add_gradient(gradient);
        };

        if (!do_nc_forces) {
            add_gradient(metatomic::Gradients::Positions, "positions", "forces");
        }
        if (vflag_global && !do_nc_stress) {
            add_gradient(metatomic::Gradients::Strain, "strain", "the virial");
        }

        requested_outputs.push_back(builder.build());
    }

    // per-atom energies are requested separately, since models do not have to
    // provide gradients for them
    if (eflag_atom) {
        if (!has_output(mta_data->capabilities->outputs(), mta_data->energy_key, metatomic::SampleKind::Atom)) {
            error->all(FLERR,
                "the model at '{}' can not compute per-atom '{}', "
                "which is needed to compute per-atom energies",
                mta_data->model_path, mta_data->energy_key
            );
        }

        requested_outputs.push_back(make_output(
            mta_data->energy_key, this->energy_unit, metatomic::SampleKind::Atom
        ));
    }

    // we can only check for atoms with high uncertainty with a per-atom output
    if (has_output(mta_data->capabilities->outputs(), mta_data->energy_uq_key, metatomic::SampleKind::Atom)) {
        requested_outputs.push_back(make_output(
            mta_data->energy_uq_key, this->energy_unit, metatomic::SampleKind::Atom
        ));
    }

    if (do_nc_forces) {
        requested_outputs.push_back(make_output(
            mta_data->nc_forces_key,
            this->energy_unit + "/" + this->length_unit,
            metatomic::SampleKind::Atom
        ));
    }
    if (vflag_global && do_nc_stress) {
        requested_outputs.push_back(make_output(
            mta_data->nc_stress_key,
            this->energy_unit + "/" + this->length_unit + "^3",
            metatomic::SampleKind::System
        ));
    }

    auto dtype = mta_data->model_dtype(lmp);

    // deal with the model requested inputs
    auto input_holders = mta_data->collect_requested_inputs(requested_outputs);

    // there is nothing to compute for domains without atoms. This has to come
    // after the checks above, since all MPI ranks must take part in them.
    if (atom->nlocal == 0) {
        return;
    }

    // transform from LAMMPS to metatomic System
    auto system = this->system_adaptor->system_from_lmp(
        mta_list,
        vflag_global && !do_nc_stress,
        dtype,
        input_holders
    );

    // only include atoms in the "all" group; atoms temporarily removed from
    // the all group (e.g. by fix_gcmc) are excluded.
    mta_data->set_selected_atoms(atom, 1);

    // run the model: one TensorMap per requested output, in the same order
    // as the requested_outputs vector.
    auto systems = std::vector<metatomic::System>();
    systems.push_back(std::move(system));

    auto results = std::vector<metatensor::TensorMap>();
    {
        auto _ = MetatomicTimer("running metatomic::execute_model");
        try {
            results = metatomic::execute_model(
                *mta_data->model,
                systems,
                mta_data->selected_atoms,
                requested_outputs,
                mta_data->check_consistency
            );
        } catch (const std::exception& e) {
            error->one(FLERR, "error evaluating the metatomic model: {}", e.what());
        }
    }

    if (results.empty()) {
        error->one(FLERR, "the model at '{}' returned no outputs", mta_data->model_path);
    }

    // access the outputs by name and sample kind, the energy can be requested
    // both per system and per atom
    auto outputs = std::map<std::pair<std::string, metatomic::SampleKind>, metatensor::TensorMap>();
    for (size_t i=0; i<results.size(); i++) {
        auto key = std::make_pair(requested_outputs[i].name(), requested_outputs[i].sample_kind());
        outputs.emplace(std::move(key), std::move(results[i]));
    }

    const bool is_float32 = (dtype.bits == 32);

    auto uncertainty = outputs.find({mta_data->energy_uq_key, metatomic::SampleKind::Atom});
    if (uncertainty != outputs.end()) {
        auto block = uncertainty->second.block_by_id(0);
        auto atoms = block_atoms(error, block.samples(), atom->nlocal, mta_data->energy_uq_key);
        auto values = block_values(error, block, is_float32, atoms.size(), mta_data->energy_uq_key);

        // only print the first 10 atoms above the threshold to avoid flooding
        // the output
        std::string atoms_message;
        size_t n_above_threshold = 0;
        for (size_t i=0; i<values.size(); i++) {
            if (values[i] > mta_data->uncertainty_threshold) {
                if (n_above_threshold < 10) {
                    auto atom_id = atom->tag[this->system_adaptor->mta_to_lmp[atoms[i]]];
                    atoms_message += (n_above_threshold > 0 ? ", " : "") + std::to_string(atom_id);
                }
                n_above_threshold += 1;
            }
        }

        if (n_above_threshold > 0) {
            error->warning(FLERR,
                "The uncertainty on atomic energies for atoms with ID [{}]{} are larger than "
                "the threshold of {}. Be careful when analyzing the results, "
                "and consider retraining the model to better describe these "
                "configurations.",
                atoms_message,
                n_above_threshold > 10 ? " and " + std::to_string(n_above_threshold - 10) + " more" : "",
                mta_data->uncertainty_threshold
            );
        }
    }

    {
        auto _ = MetatomicTimer("storing model output in LAMMPS data structures");

        const auto& mta_to_lmp = this->system_adaptor->mta_to_lmp;

        // store the energy if requested
        if (eflag_atom) {
            auto block = outputs.at({mta_data->energy_key, metatomic::SampleKind::Atom}).block_by_id(0);
            auto atoms = block_atoms(error, block.samples(), atom->nlocal, mta_data->energy_key);
            auto values = block_values(error, block, is_float32, atoms.size(), mta_data->energy_key);

            for (size_t i=0; i<atoms.size(); i++) {
                auto atom_i = mta_to_lmp[atoms[i]];
                eatom[atom_i] += this->scale * values[i];
            }
        }

        if (eflag_global) {
            auto block = outputs.at({mta_data->energy_key, metatomic::SampleKind::System}).block_by_id(0);
            auto values = block_values(error, block, is_float32, 1, mta_data->energy_key);

            auto sum = 0.0;
            for (auto value: values) {
                sum += value;
            }
            eng_vdwl += this->scale * sum;
        }

        // store forces: either from the NC output directly, or from the
        // gradient of the energy w.r.t. positions
        auto forces_buffer = std::vector<double>(3 * mta_to_lmp.size(), 0.0);
        if (do_nc_forces) {
            auto block = outputs.at({mta_data->nc_forces_key, metatomic::SampleKind::Atom}).block_by_id(0);
            auto atoms = block_atoms(error, block.samples(), atom->nlocal, mta_data->nc_forces_key);
            auto values = block_values(error, block, is_float32, 3 * atoms.size(), mta_data->nc_forces_key);

            for (size_t i=0; i<atoms.size(); i++) {
                for (size_t k=0; k<3; k++) {
                    forces_buffer[3 * atoms[i] + k] = values[3 * i + k];
                }
            }
        } else if (need_energy_gradient) {
            // the gradient is the opposite of the forces, and the samples can
            // contain multiple entries for the same atom
            auto block = outputs.at({mta_data->energy_key, metatomic::SampleKind::System}).block_by_id(0);
            auto gradient = block.gradient("positions");
            auto atoms = block_atoms(error, gradient.samples(), mta_to_lmp.size(), mta_data->energy_key);
            auto values = block_values(error, gradient, is_float32, 3 * atoms.size(), mta_data->energy_key);

            for (size_t i=0; i<atoms.size(); i++) {
                for (size_t k=0; k<3; k++) {
                    forces_buffer[3 * atoms[i] + k] -= values[3 * i + k];
                }
            }
        }
        this->store_forces(forces_buffer.data(), forces_buffer.size() / 3);

        assert(!vflag_fdotr);

        if (vflag_global) {
            // row-major 3x3 matrix
            auto virial_matrix = std::vector<double>(9, 0.0);
            if (do_nc_stress) {
                auto block = outputs.at({mta_data->nc_stress_key, metatomic::SampleKind::System}).block_by_id(0);
                auto values = block_values(error, block, is_float32, 9, mta_data->nc_stress_key);

                // virial = - stress * volume
                for (size_t i=0; i<9; i++) {
                    virial_matrix[i] = -values[i] * compute_volume(domain);
                }
            } else {
                // the virial is the opposite of the gradient of the energy w.r.t. strain
                auto block = outputs.at({mta_data->energy_key, metatomic::SampleKind::System}).block_by_id(0);
                auto gradient = block.gradient("strain");
                auto values = block_values(error, gradient, is_float32, 9, mta_data->energy_key);

                for (size_t i=0; i<9; i++) {
                    virial_matrix[i] -= values[i];
                }
            }

            virial[0] += this->scale * virial_matrix[0];
            virial[1] += this->scale * virial_matrix[4];
            virial[2] += this->scale * virial_matrix[8];

            virial[3] += this->scale * 0.5 * (virial_matrix[1] + virial_matrix[3]);
            virial[4] += this->scale * 0.5 * (virial_matrix[2] + virial_matrix[6]);
            virial[5] += this->scale * 0.5 * (virial_matrix[5] + virial_matrix[7]);
        }
    }
}

void PairMetatomic::store_forces(const double* forces, uintptr_t n_atoms) {
    for (uintptr_t i=0; i<n_atoms && i < static_cast<uintptr_t>(atom->nlocal); i++) {
        atom->f[i][0] += this->scale * forces[3*i + 0];
        atom->f[i][1] += this->scale * forces[3*i + 1];
        atom->f[i][2] += this->scale * forces[3*i + 2];
    }

    // ghost atom forces only exist when forces come from the energy gradient
    using NCMode = PairMetatomicData::NonConservativeMode;
    const auto nc_mode = mta_data->non_conservative;
    if (nc_mode == NCMode::OFF || nc_mode == NCMode::STRESS) {
        const auto& mta_to_lmp = this->system_adaptor->mta_to_lmp;
        for (uintptr_t i=atom->nlocal; i<n_atoms; i++) {
            auto atom_i = mta_to_lmp[i];
            atom->f[atom_i][0] += this->scale * forces[3*i + 0];
            atom->f[atom_i][1] += this->scale * forces[3*i + 1];
            atom->f[atom_i][2] += this->scale * forces[3*i + 2];
        }
    }
}
