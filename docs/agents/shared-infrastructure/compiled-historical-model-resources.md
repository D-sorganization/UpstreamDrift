### Compiled Historical Model Resources

workspace.load_native_fit_binding returns one NativeFitBinding over the canonical
MatchingPlant factory. MuJoCo exposes compiled coordinate_units through the
optional ScalarCoordinateUnits protocol, with slide m and hinge rad units in
named order. Projection and native refitting reuse this resource; efforts checks
exact model/fit hashes, ordered units and authored timing before native command
mapping. Scientific acceptance remains independent. See the
[Native Resource Procedure](../../development/necromatcher-native-resources.md).
