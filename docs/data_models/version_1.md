```{eval-rst}
:tocdepth: 3
```

```{currentModule} mdio.builder.schemas.v1.dataset

```

# MDIO v1

```{article-info}
:author: Altay Sansal
:date: "{sub-ref}`today`"
:read-time: "{sub-ref}`wordcount-minutes` min read"
:class-container: sd-p-0 sd-outline-muted sd-rounded-3 sd-font-weight-light
```

## Intro

```{eval-rst}
.. autosummary:: Dataset
.. autosummary:: DatasetMetadata
```

## Reference

:::{dropdown} Dataset
:open:

```{eval-rst}
.. autopydantic_model:: Dataset
    :inherited-members: BaseModel

.. autopydantic_model:: DatasetMetadata
    :inherited-members: BaseModel
```

:::
:::{dropdown} Variable

```{eval-rst}
.. autopydantic_model:: mdio.builder.schemas.v1.variable.Variable
    :inherited-members: BaseModel

.. autopydantic_model:: mdio.builder.schemas.v1.variable.Coordinate
    :inherited-members: BaseModel

.. autopydantic_model:: mdio.builder.schemas.v1.variable.CoordinateMetadata
    :inherited-members: BaseModel

.. autopydantic_model:: mdio.builder.schemas.v1.variable.VariableMetadata
    :inherited-members: BaseModel
```

:::

:::{dropdown} Header Variable
:open:

```{eval-rst}
.. autopydantic_model:: mdio.builder.schemas.v1.variable.HeaderVariable
    :inherited-members: BaseModel

.. autopydantic_model:: mdio.builder.schemas.v1.variable.HeaderVariableMetadata
    :inherited-members: BaseModel
```

Header variables are metadata-only: their content lives in their
``attributes``, not in array data. When serialized to a creation JSON
(``model_dump(by_alias=True)``), the optional fields of the headerVariables
extension never emit ``null`` sentinels: an unset ``longName`` or
``metadata`` is omitted entirely, and a dataset without header variables
omits the root ``headerVariables`` key. This keeps the output directly
consumable by consumers whose strict schemas have no null branches for
these fields. Optional fields of the pre-existing ``variables`` entries
keep their historical serialization (including ``null``).

Shaped headers resolve their dimension labels against the optional root
``dimensions`` catalog (``list[NamedDimension]``) merged with the
dimensions variables embed. The builder emits the root catalog only for
standalone declarations: labels a shaped header references that no
variable embeds. Like ``headerVariables``, an unset root ``dimensions``
is omitted from serialization rather than emitted as ``null``. The
builder's registry rejects a re-declared label with a conflicting size
and enforces positive-integer sizes (booleans included) with
``ValueError``; the raw pydantic model is laxer, coercing ``"4"``,
``8.0`` and ``true`` to an integer size while ``false`` fails the
positive bound — serialized documents always carry normalized integers.

:::

:::{dropdown} Units

```{eval-rst}
.. automodule:: mdio.builder.schemas.v1.units
    :members: LengthUnitModel,
              TimeUnitModel,
              AngleUnitModel,
              DensityUnitModel,
              SpeedUnitModel,
              FrequencyUnitModel,
              VoltageUnitModel
```

:::

:::{dropdown} Stats

```{eval-rst}
.. autopydantic_model:: mdio.builder.schemas.v1.stats.SummaryStatistics

.. autopydantic_model:: mdio.builder.schemas.v1.stats.EdgeDefinedHistogram
    :inherited-members: BaseModel

.. autopydantic_model:: mdio.builder.schemas.v1.stats.CenteredBinHistogram
    :inherited-members: BaseModel
```

:::

:::{dropdown} Enums

```{eval-rst}
.. autoclass:: mdio.builder.schemas.v1.units.AngleUnitEnum()
    :members:
    :undoc-members:
    :member-order: bysource

.. autoclass:: mdio.builder.schemas.v1.units.DensityUnitEnum()
    :members:
    :undoc-members:
    :member-order: bysource

.. autoclass:: mdio.builder.schemas.v1.units.FrequencyUnitEnum()
    :members:
    :undoc-members:
    :member-order: bysource

.. autoclass:: mdio.builder.schemas.v1.units.LengthUnitEnum()
    :members:
    :undoc-members:
    :member-order: bysource

.. autoclass:: mdio.builder.schemas.v1.units.SpeedUnitEnum()
    :members:
    :undoc-members:
    :member-order: bysource

.. autoclass:: mdio.builder.schemas.v1.units.TimeUnitEnum()
    :members:
    :undoc-members:
    :member-order: bysource

.. autoclass:: mdio.builder.schemas.v1.units.VoltageUnitEnum()
    :members:
    :undoc-members:
    :member-order: bysource
```

:::
