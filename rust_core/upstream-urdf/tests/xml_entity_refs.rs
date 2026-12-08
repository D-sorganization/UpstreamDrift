//! Entity-reference handling after the quick-xml 0.41 upgrade (UD #16376).
//!
//! quick-xml 0.41 reports `&amp;` and `&#38;` as separate `GeneralRef` events
//! instead of unescaping them inside `Text`, so each parser must keep reading
//! past them and the raw-subtree capture must still re-emit the decoded text.

use upstream_urdf::{parse_mjcf_str, parse_urdf_str};

#[test]
fn urdf_attribute_entities_are_decoded() {
    let xml = r#"<?xml version="1.0"?>
<robot name="a&amp;b">
  <link name="base"/>
</robot>"#;
    let robot = parse_urdf_str(xml).expect("URDF with an escaped attribute parses");
    assert_eq!(robot.name, "a&b");
}

#[test]
fn urdf_text_entities_do_not_abort_the_parse() {
    let xml = r#"<?xml version="1.0"?>
<robot name="r">
  <!-- note --> &lt;ignored&gt; &#38; text
  <link name="base"/>
</robot>"#;
    // Text outside modelled elements is ignored; the reference events must not error.
    let robot = parse_urdf_str(xml).expect("text entity references are skipped");
    assert_eq!(robot.links.len(), 1);
}

#[test]
fn mjcf_default_block_keeps_decoded_entity_text() {
    let xml = r#"<mujoco model="m">
  <extra>fish &amp; chips &#60; 3 &quot;ok&quot;</extra>
  <worldbody/>
</mujoco>"#;
    let doc = parse_mjcf_str(xml).expect("MJCF with entity text parses");
    let raw = &doc.extras[0].xml;
    assert!(
        raw.contains("fish &amp; chips &lt; 3 &quot;ok&quot;"),
        "re-escaped text lost its entities: {raw}"
    );
}

#[test]
fn mjcf_unknown_entity_is_rejected() {
    let xml = r#"<mujoco model="m"><extra>x &nope; y</extra><worldbody/></mujoco>"#;
    assert!(parse_mjcf_str(xml).is_err());
}
