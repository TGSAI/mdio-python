"""Unit schemas specific to MDIO v1."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pint import UnitRegistry

from mdio.builder.schemas.units import UnitEnum
from mdio.builder.schemas.units import create_unit_model

if TYPE_CHECKING:
    from mdio.builder.schemas.core import CamelCaseStrictModel

ureg: UnitRegistry[float] = UnitRegistry()
ureg.formatter.default_format = "~C"  # compact, abbreviated (symbol).


class LengthUnitEnum(UnitEnum):
    """Enum class representing metric units of length."""

    MILLIMETER = ureg.millimeter
    CENTIMETER = ureg.centimeter
    METER = ureg.meter
    KILOMETER = ureg.kilometer

    INCH = ureg.inch
    FOOT = ureg.foot
    YARD = ureg.yard
    MILE = ureg.mile


class TimeUnitEnum(UnitEnum):
    """Enum class representing units of time."""

    NANOSECOND = ureg.nanosecond
    MICROSECOND = ureg.microsecond
    MILLISECOND = ureg.millisecond
    SECOND = ureg.second
    MINUTE = ureg.minute
    HOUR = ureg.hour
    DAY = ureg.day


class DensityUnitEnum(UnitEnum):
    """Enum class representing units of density."""

    GRAMS_PER_CC = ureg.gram / ureg.centimeter**3
    KILOGRAMS_PER_M3 = ureg.kilogram / ureg.meter**3
    POUNDS_PER_GAL = ureg.pounds / ureg.gallon


class SpeedUnitEnum(UnitEnum):
    """Enum class representing units of speed."""

    METERS_PER_SECOND = ureg.meter / ureg.second
    FEET_PER_SECOND = ureg.feet / ureg.second


class AngleUnitEnum(UnitEnum):
    """Enum class representing units of angle."""

    DEGREES = ureg.degree
    RADIANS = ureg.radian


class FrequencyUnitEnum(UnitEnum):
    """Enum class representing units of frequency."""

    HERTZ = ureg.hertz


class VoltageUnitEnum(UnitEnum):
    """Enum class representing units of voltage."""

    MICROVOLT = ureg.microvolt
    MILLIVOLT = ureg.millivolt
    VOLT = ureg.volt


if TYPE_CHECKING:
    # Pydantic's dynamic models expose only their base class to static checkers.
    class LengthUnitModel(CamelCaseStrictModel):
        """Model representing units of length."""

        length: LengthUnitEnum

    class TimeUnitModel(CamelCaseStrictModel):
        """Model representing units of time."""

        time: TimeUnitEnum

    class DensityUnitModel(CamelCaseStrictModel):
        """Model representing units of density."""

        density: DensityUnitEnum

    class SpeedUnitModel(CamelCaseStrictModel):
        """Model representing units of speed."""

        speed: SpeedUnitEnum

    class AngleUnitModel(CamelCaseStrictModel):
        """Model representing units of angle."""

        angle: AngleUnitEnum

    class FrequencyUnitModel(CamelCaseStrictModel):
        """Model representing units of frequency."""

        frequency: FrequencyUnitEnum

    class VoltageUnitModel(CamelCaseStrictModel):
        """Model representing units of voltage."""

        voltage: VoltageUnitEnum

else:
    LengthUnitModel = create_unit_model(LengthUnitEnum, "LengthUnitModel", "length", __name__)
    TimeUnitModel = create_unit_model(TimeUnitEnum, "TimeUnitModel", "time", __name__)
    DensityUnitModel = create_unit_model(DensityUnitEnum, "DensityUnitModel", "density", __name__)
    SpeedUnitModel = create_unit_model(SpeedUnitEnum, "SpeedUnitModel", "speed", __name__)
    AngleUnitModel = create_unit_model(AngleUnitEnum, "AngleUnitModel", "angle", __name__)
    FrequencyUnitModel = create_unit_model(FrequencyUnitEnum, "FrequencyUnitModel", "frequency", __name__)
    VoltageUnitModel = create_unit_model(VoltageUnitEnum, "VoltageUnitModel", "voltage", __name__)


# Composite model types
AllUnitModel = (
    LengthUnitModel
    | TimeUnitModel
    | AngleUnitModel
    | DensityUnitModel
    | SpeedUnitModel
    | FrequencyUnitModel
    | VoltageUnitModel
)
