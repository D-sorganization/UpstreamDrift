# Shaft Bench Record

**Status: awaiting bench data.** No study shaft has been measured. The measurement is deferred under [DV-17186](../development/planning/DV-17186.md) (issue [#17186](https://github.com/D-sorganization/UpstreamDrift/issues/17186)). This page says what to measure, how to record it, and what the software does with it.

## What to Measure

Measure at least three individually identified study shafts. For each shaft:

| Quantity            | Method                                                                 | Unit in the Record |
| ------------------- | ---------------------------------------------------------------------- | ------------------ |
| Length              | Butt end to tip end                                                    | `m`                |
| Mass                | Calibrated scale                                                       | `kg`               |
| Balance Point       | Balance-point fixture, distance from the butt end                      | `m`                |
| Clamped Frequency   | First bending frequency at a stated clamp length and tip mass          | `Hz`               |
| Bending Stiffness   | Three-point bending at stations along the shaft, with the support span | `N m^2`            |
| Torsional Stiffness | Torsion test, at stations or as one value over a stated gauge length   | `N m^2`            |

All positions are measured from the butt end in metres. Convert cycles per minute to hertz (divide by 60) before recording; other units are refused.

## Minimum Repeats

DV-17186 requires every quantity to be repeated at least three times, with the shaft removed and remounted each time. A record marked as measured is refused with fewer than three repeats, or without remounting.

For every quantity, record the instrument, its calibration date, the method, the number of repeats, the standard deviation across the repeats and the standard uncertainty. The standard uncertainty cannot be smaller than the standard deviation divided by the square root of the number of repeats.

## Where to Place the Bending Stations

- The first station must lie at or before the edge of the frequency clamp. The bending moment is largest there, so a gap would make the consistency check meaningless, and the check refuses it.
- At the tip, up to 20 percent of the free length may stay unmeasured. The consistency check then holds the last value and reports the length of the gap.
- State the span the stations cover (`span_start_m`, `span_end_m`). Stiffness is interpolated linearly inside that span and never extrapolated.

## How to Record It

Fill in one file per shaft. Replace every `<...>`; numbers are written without quotation marks. The template is refused as it stands.

```json
{
  "schema": "ud-shaft-bench-record/v1",
  "shaft_id": "<identifier marked on the shaft>",
  "description": "<make, model and marking>",
  "trim_state": "<trim and assembly state as measured>",
  "bending_plane": "<bending plane or clocking>",
  "length": {
    "value": "<measured value>",
    "unit": "m",
    "repeat_sd": "<standard deviation across repeats>",
    "standard_uncertainty": "<standard uncertainty>",
    "procedure": {
      "instrument": "<instrument>",
      "calibration_date": "<date>",
      "method": "<method>",
      "repeats": "<number of repeats>",
      "remounted_between_repeats": "<true or false>"
    }
  },
  "mass": {
    "value": "<measured value>",
    "unit": "kg",
    "repeat_sd": "<standard deviation across repeats>",
    "standard_uncertainty": "<standard uncertainty>",
    "procedure": {
      "instrument": "<instrument>",
      "calibration_date": "<date>",
      "method": "<method>",
      "repeats": "<number of repeats>",
      "remounted_between_repeats": "<true or false>"
    }
  },
  "balance_point": {
    "value": "<measured value>",
    "unit": "m",
    "repeat_sd": "<standard deviation across repeats>",
    "standard_uncertainty": "<standard uncertainty>",
    "procedure": {
      "instrument": "<instrument>",
      "calibration_date": "<date>",
      "method": "<method>",
      "repeats": "<number of repeats>",
      "remounted_between_repeats": "<true or false>"
    }
  },
  "clamped_frequency": {
    "frequency": {
      "value": "<measured value>",
      "unit": "Hz",
      "repeat_sd": "<standard deviation across repeats>",
      "standard_uncertainty": "<standard uncertainty>",
      "procedure": {
        "instrument": "<instrument>",
        "calibration_date": "<date>",
        "method": "<method>",
        "repeats": "<number of repeats>",
        "remounted_between_repeats": "<true or false>"
      }
    },
    "clamp_length_m": "<clamp length used>",
    "tip_mass_kg": "<tip mass used>"
  },
  "bending_stiffness": {
    "unit": "N m^2",
    "span_start_m": "<start of the covered span>",
    "span_end_m": "<end of the covered span>",
    "test_span_m": "<distance between the supports>",
    "stations": [
      {
        "position_m": "<distance from the butt>",
        "value": "<measured value>",
        "repeat_sd": "<standard deviation across repeats>",
        "standard_uncertainty": "<standard uncertainty>"
      }
    ],
    "procedure": {
      "instrument": "<instrument>",
      "calibration_date": "<date>",
      "method": "<method, with the applied loads>",
      "repeats": "<number of repeats>",
      "remounted_between_repeats": "<true or false>"
    }
  },
  "torsional_stiffness": {
    "stiffness": {
      "value": "<measured value>",
      "unit": "N m^2",
      "repeat_sd": "<standard deviation across repeats>",
      "standard_uncertainty": "<standard uncertainty>",
      "procedure": {
        "instrument": "<instrument>",
        "calibration_date": "<date>",
        "method": "<method, with the applied torque>",
        "repeats": "<number of repeats>",
        "remounted_between_repeats": "<true or false>"
      }
    },
    "gauge_length_m": "<loaded length>"
  },
  "measured_on": "<date of the measurements>",
  "operator": "<accountable person>",
  "raw_data_reference": "<where the raw loads, deflections and twists are kept>",
  "raw_data_sha256": "<SHA-256 of the raw data file>",
  "measured": "<true or false>"
}
```

If `GJ` was measured at stations, give `torsional_stiffness` the same form as `bending_stiffness`; `test_span_m` is then the loaded length of each station test.

`load_bench_record(path)` in `src/shared/python/prediction_validation/bench_record.py` checks the file against `schemas/shaft-bench-record-v1.json` and then against the rules above. Set `measured` to `true` only for values taken from a physical shaft. Example files are built with `ShaftBenchRecord.synthetic_example(...)`; they carry the label in their description and are refused wherever evidence is needed.

## The Consistency Check

`consistency_check(record)` computes the clamped frequency that the measured bending stiffness, shaft mass and tip mass imply, and compares it with the measured frequency. It assumes a perfect clamp, a mass spread evenly along the shaft and a point mass at the tip.

A relative difference above 5 percent is flagged. That tolerance is an assumption, not a result of bench data. The flag means that the bench set-up should be looked at (clamp slip, units, station positions). It is not a verdict on the shaft.

## How the Record Feeds the Plant Today

`stiffness_scale_from_bench(record, club, flex)` returns the single stiffness multiplier with which the existing shaft model meets the measured clamped frequency in the bench's own clamp and with its tip mass. Use one scale per study shaft as `shaft_stiffness_scale` of the `grip_driven_shaft` plant. The club's length and shaft mass per length must match the bench shaft, and the same club, shaft mass and flex rating must be used in the plant.

One frequency fixes one number: the overall bending stiffness. The shape of the measured `EI(s)`, the torsional stiffness, the balance point and the damping are not transferred.

The paired study needs a measured record for every shaft of its study plan. The
signed plan pins the digest of each record, and a synthetic example is refused.
Every receipt of the `grip_driven_shaft` plant is currently `blocked` while audit
finding `UD-L-19` is open.

## What Is Still Missing

1. **The measurements.** Shafts, bench, calibrated instruments, an operator and owner approval are all outstanding in DV-17186.
2. **A chain builder that accepts a measured profile.** `build_shaft_chain` always starts from a generic tapered tube. It has no input for measured `EI(s)` or `GJ(s)`.
3. **The bench-measured declaration.** The chain always reports the profile status `default_not_measured`, so a receipt cannot yet declare a shaft as bench-measured, not even with a scale taken from a record.

Items 2 and 3 are the second acceptance criterion of issue #17186, which stays open.
