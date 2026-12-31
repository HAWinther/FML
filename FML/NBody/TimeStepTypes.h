#ifndef FML_TIME_STEP_TYPES_H
#define FML_TIME_STEP_TYPES_H
namespace FML::NBODY {
    enum class TimestepMethod { Quinn, Tassev, FastPM, BullFrog, PowerFrog };
    enum class ScaleFactorSpacing { Linear, Logarithmic, Powerlaw, GrowthFactor };
    /// The order of the operations for Quinn and FastPM: kick-drift-kick, drift-kick-drift or the 4th-order method of
    /// Yoshida (1990), three KDK leapfrogs of w1, 1 - 2 w1 and w1 steps with w1 = 1/(2 - 2^(1/3)): 3 forces per step
    enum class TimestepAlgorithm { KDK, DKD, Yoshida };
    struct TimestepOptions {
        TimestepMethod method{TimestepMethod::Quinn};
        ScaleFactorSpacing spacing{ScaleFactorSpacing::Linear};
        double cola_nLPT{-2.5};
        double spacing_power{1.0};
        TimestepAlgorithm algorithm{TimestepAlgorithm::KDK};
    };
} // namespace FML::NBODY
#endif
