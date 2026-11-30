// Copyright 2024 The Regents of the University of California
// Copyright 2024-2025 Cornell University
// released under BSD 3-Clause License
// author: Kevin Laeufer <laeufer@cornell.edu>

use rustc_hash::FxHashSet;
use wellen::simple::*;
use wellen::*;

fn check_no_duplicate_scopes(h: &Hierarchy) {
    let mut todo = Vec::from_iter(h.scopes());
    while let Some(scope) = todo.pop() {
        let scope = &h[scope];
        let mut seen = FxHashSet::default();
        for child in scope.scopes(h) {
            todo.push(child);
            let name = h[child].name(h);
            assert!(
                !seen.contains(name),
                "Duplicate scope of same name `{name}` found in {}",
                scope.full_name(h)
            );
            seen.insert(name.to_string());
        }
    }
}

fn check_no_duplicate_var(h: &Hierarchy) {
    let mut todo = Vec::from_iter(h.all_scopes());
    while let Some(scope) = todo.pop() {
        let mut seen = FxHashSet::default();
        for child in h[scope].vars(h) {
            let name = h[child].name(h);
            assert!(
                !seen.contains(name),
                "Duplicate var of same name `{name}` found in {}",
                h[scope].full_name(h)
            );
            seen.insert(name.to_string());
        }
    }
}

#[test]
fn test_vcd_not_starting_at_zero() {
    let filename = "inputs/gameroy/trace_prefix.vcd";
    let mut waves = read(filename).expect("failed to parse");

    let (pc, sp) = {
        let h = waves.hierarchy();

        // the first signal change only happens at 4
        assert_eq!(waves.time_table()[0], 4);

        let top = h.first_scope().unwrap();
        assert_eq!("gameroy", top.name(h));
        let cpu = &h[top.scopes(h).next().unwrap()];
        assert_eq!("cpu", cpu.name(h));

        let pc = &h[cpu.vars(h).find(|r| h[*r].name(h) == "pc").unwrap()];
        assert_eq!("gameroy.cpu.pc", pc.full_name(h));
        let sp = &h[cpu.vars(h).find(|r| h[*r].name(h) == "sp").unwrap()];
        assert_eq!("gameroy.cpu.sp", sp.full_name(h));
        (pc.clone(), sp.clone())
    };

    // querying a signal before it has a value should return none
    waves.load_signals(&[pc.signal_ref(), sp.signal_ref()]);

    // pc is fine since it changes at 4 which is time_table idx 0
    let pc_signal = waves.get_signal(pc.signal_ref()).unwrap();
    assert!(pc_signal.get_offset(0).is_some());

    // sp only changes at 16 which is time table idx 1
    let sp_signal = waves.get_signal(sp.signal_ref()).unwrap();
    assert!(sp_signal.get_offset(1).is_some());
    assert!(sp_signal.get_offset(0).is_none());
}

/// If a VCD records a change to an input, but the value is the same, our signal loader ensures to remove that change.
#[test]
fn test_vcd_with_fake_changes() {
    let filename = "inputs/surfer/issue_145.vcd";
    let waves = read(filename).expect("failed to parse");
    check_no_fake_changes(waves);
}

/// Make sure that we also do not get duplicate changes for the fst
#[test]
fn test_fst_created_from_vcd_with_fake_changes() {
    let filename = "inputs/surfer/issue_145.vcd.fst";
    let waves = read(filename).expect("failed to parse");
    check_no_fake_changes(waves);
}

fn check_no_fake_changes(mut waves: Waveform) {
    let data = {
        let h = waves.hierarchy();
        let logic = h.first_scope().unwrap();
        h[logic.vars(h).next().unwrap()].clone()
    };
    assert_eq!(data.full_name(waves.hierarchy()), "logic.data");

    waves.load_signals(&[data.signal_ref()]);
    let signal = waves.get_signal(data.signal_ref()).unwrap();

    assert_eq!(
        signal.time_indices(),
        [0],
        "The signal never actually changes, thus only a change at zero should be recorded."
    );

    // make sure there are no delta cycles
    let offset = signal.get_offset(0).unwrap();
    assert_eq!(offset.elements, 1);
    assert_eq!(offset.next_index, None);
}

/// If a VCD contains a time change that goes back in time, wellen will skip it.
#[test]
fn test_vcd_with_decreasing_time() {
    let filename = "inputs/wellen/issue_5.vcd";
    let waves = read(filename).expect("failed to parse");
    assert_eq!(waves.time_table(), [4, 5]);
}

/// This VCD has multiple overlapping scopes that need to be merged.
/// src: https://gitlab.com/surfer-project/surfer/-/issues/256
#[test]
fn test_vcd_scope_merging() {
    let filename = "inputs/icarus/surfer_issue_256.vcd";
    let waves = read(filename).expect("failed to parse");
    let h = waves.hierarchy();
    let top_scopes = h.scopes().map(|s| h[s].full_name(h)).collect::<Vec<_>>();
    assert_eq!(top_scopes, ["tb"]);
    check_no_duplicate_scopes(h);
}

/// This test file was provided by Gianluca Bellocchi in the following issue:
/// https://github.com/ekiwi/wellen/issues/27
/// Because of our automatic scope creation from variable names, we aren't able to run a diff test
/// on this file which is why we opt to just check that we can load it without crashing.
#[test]
fn load_vivado_surfer_test() {
    let filename = "inputs/vivado/vivado_surfer_test.vcd";
    let waves = read(filename).expect("failed to parse");
    check_no_duplicate_scopes(waves.hierarchy());
}

/// A user reported problems with parsing a VCD that contains change value entries for a 0-bit signal
/// https://github.com/ekiwi/wellen/issues/28
/// The VCD was created by a VHDL simulator, and thus it isn't possible to compare the hierarchy
/// we create directly.
#[test]
fn load_github_issue_28() {
    let filename = "inputs/github_issues/issue28.vcd";
    let _waves = read(filename).expect("failed to parse");
}

/// This invalid VCD file used to crash wellen instead of returning an error.
/// https://github.com/ekiwi/wellen/issues/18
#[test]
fn load_github_issue_18() {
    let filename = "inputs/github_issues/issue18.vcd";
    let opts = LoadOptions {
        multi_thread: false,
        remove_scopes_with_empty_name: false,
    };
    let r = read_with_options(filename, &opts);
    assert!(r.is_err());
    assert!(r.err().unwrap().to_string().contains("expected an id"));
}

/// A value change that refers to an id which was never declared by a `$var` used to panic.
/// https://github.com/ekiwi/wellen/issues/152
#[test]
fn undeclared_id_is_an_error_issue_152() {
    let opts = LoadOptions {
        multi_thread: false,
        remove_scopes_with_empty_name: false,
    };
    // the second file declares an id that is far from the others, which switches to an id map
    for filename in [
        "inputs/github_issues/undeclared_id.vcd",
        "inputs/github_issues/undeclared_id_map.vcd",
    ] {
        let r = read_with_options(filename, &opts);
        assert!(r.is_err(), "{filename} should fail to load");
        assert!(r.err().unwrap().to_string().contains("never declared"));
    }
}

/// https://github.com/ekiwi/wellen/issues/36
/// The problem was that wellen was interpreting an array index as a bit index.
/// We are working around this now by checking bit index against the width.
#[test]
fn amaranth_array_support_issue_36() {
    let filename = "inputs/amaranth/array-names_wellen_issue_36.vcd";
    let waves = read(filename).expect("failed to parse");
    let h = waves.hierarchy();
    let o_md_0_0 = &h[h
        .lookup_var(&["bench", "top", "\\o_md", "[0]"], "[0]")
        .expect("failed to find bench.top.o_md.[0].[0]")];
    assert!(o_md_0_0.index().is_none());
    assert_eq!(o_md_0_0.length(h), Some(32));
}

#[test]
fn load_github_issue_42() {
    let filename = "inputs/github_issues/issue42.vcd";
    let _waves = read(filename).expect("failed to parse");
}

/// https://github.com/ekiwi/wellen/issues/40
/// Invalid commands in the VCD file should lead to an error being returned, not a panic.
#[test]
fn load_github_issue_40() {
    let filename = "inputs/github_issues/issue40.vcd";
    let r = read(filename);
    assert!(r.is_err());
    assert!(
        r.err()
            .unwrap()
            .to_string()
            .contains("unknown or invalid command")
    );
}

/// Time stamps ending with .0 can show up from Migen. Make sure they can be parsed.
#[test]
fn load_github_issue_55_float_time_stamp() {
    let filename = "inputs/migen/migen.vcd";
    let _waves = read(filename).expect("failed to parse");
}

/// Error for float time stamps that does not have a zero fractional part.
/// Migen will not produce these, but someone may...
#[test]
fn load_github_issue_55_fractional_time_stamp() {
    let filename = "inputs/migen/fractional_time_stamp.vcd";
    let r = read(filename);
    assert!(r.is_err());
    assert!(r.err().unwrap().to_string().contains("parse an integer"));
}

/// This test file used to lead to very long runtimes, until we fixed a O(n**2) problem.
#[test]
fn load_icarus_gatelevel_netlist_pull_61() {
    let filename = "inputs/icarus/gatelevel_netlist_large_hierarchy_wellen_pull_61.vcd";
    let _waves = read(filename).expect("failed to parse");
}

/// This tests support for the custom enum table encoding in a VCD
/// see: https://github.com/ekiwi/wellen/issues/43
#[test]
fn enum_definitions_from_vcd_issue_43() {
    let filename = "inputs/ghdl/oscar/vhdltype.vcd";
    let waves = read(filename).expect("failed to parse");
    let h = waves.hierarchy();
    let swap_var = h
        .lookup_var(&["ve_manual_tb", "memreg_c_i"], "swap")
        .expect("failed to find variable");
    let (swap_enum_name, swap_enum_map) = h[swap_var].enum_type(h).expect("enum type is missing");
    assert_eq!(swap_enum_name, "swap_t");
    assert_eq!(
        swap_enum_map,
        [
            ("00000000", "noswap"),
            ("00000001", "swap"),
            ("00000010", "switch")
        ]
    );
}

/// Tests that we correctly generate a delta cycle in the case where a signal
/// changes from its initial value to a different one at time step zero.
/// This would always work for single threaded, but used to fail for multi-threaded VCD parsing.
#[test]
fn vcd_delta_cycle_at_zero() {
    // find clock signal changes
    let single_thread = LoadOptions {
        multi_thread: true,
        remove_scopes_with_empty_name: false,
    };

    let mut wave =
        wellen::simple::read_with_options("inputs/pymtl3/CGRA.vcd", &single_thread).unwrap();
    let clk = wave.hierarchy().lookup_var(&["top"], "clk").unwrap();
    let clk_signal_ref = wave.hierarchy()[clk].signal_ref();
    wave.load_signals(&[clk_signal_ref]);
    let clk_signal = wave.get_signal(clk_signal_ref).unwrap();
    let at_zero = clk_signal.get_offset(0).unwrap();
    assert_eq!(
        clk_signal
            .get_value_at(&at_zero, 0)
            .to_bit_string()
            .unwrap(),
        "0"
    );
    assert_eq!(at_zero.elements, 2);
    assert_eq!(
        clk_signal
            .get_value_at(&at_zero, 1)
            .to_bit_string()
            .unwrap(),
        "1"
    );

    // TODO: the problem is that because of multi threading, we get two different time table indices
    //       for time zero, that needs to be avoided!
}

/// Conversion of escaped character sequences in VCD string values to proper UTF-8 strings.
#[test]
fn vcd_character_encoding() {
    let filename = "inputs/nvc/shortstring.vcd";
    let mut waves = read(filename).expect("failed to parse");
    let data = {
        let test_scope = &waves.hierarchy()[waves
            .hierarchy()
            .lookup_scope(&["string_test", "test_string"])
            .expect("failed to find string_test.test_string")];
        waves.hierarchy()[test_scope.vars(waves.hierarchy()).next().unwrap()].clone()
    };
    waves.load_signals(&[data.signal_ref()]);
    let signal = waves.get_signal(data.signal_ref()).unwrap();
    let offset = signal.get_offset(0).unwrap();
    assert_eq!(
        signal.get_value_at(&offset, 1),
        SignalValueRef::String("En lång röd räv                                   ")
    );
    let offset = signal.get_offset(1).unwrap();
    assert_eq!(
        signal.get_value_at(&offset, 0),
        SignalValueRef::String("Viel \"spaß\" und überraschung¡                     ")
    );
    let offset = signal.get_offset(2).unwrap();
    assert_eq!(
        signal.get_value_at(&offset, 0),
        SignalValueRef::String("3±0.3°C and ½×¾ cup of sugar                      ")
    );
}

/// QuestaSim splits up bit-vectors into their individual bits in some cases.
/// We need to undo this split similar to what GTKWave does.
#[test]
fn vcd_questa_sim_undo_bit_split() {
    let filename = "inputs/questa-sim/wellen-issue-57-uart.vcd";
    let mut waves = read(filename).expect("failed to parse");
    let prescale_ref = waves
        .hierarchy()
        .lookup_var(&[&"tb_uart", &"dut"], &"prescale")
        .expect("failed to find prescale!");
    let prescale = waves.hierarchy()[prescale_ref].clone();
    assert_eq!(
        prescale.full_name(waves.hierarchy()),
        "tb_uart.dut.prescale"
    );

    check_no_duplicate_var(waves.hierarchy());
    // we expect prescale to be reassembled from the individual bit signals
    assert_eq!(prescale.index().unwrap().msb(), 15);
    assert_eq!(prescale.index().unwrap().lsb(), 0);
    assert_eq!(prescale.length(waves.hierarchy()), Some(16));

    check_no_duplicate_var(waves.hierarchy());

    // load and verify the values of the prescale variable which have been assembled from individual bit signals
    waves.load_signals(&[prescale.signal_ref()]);
    let prescale_signal = waves.get_signal(prescale.signal_ref()).unwrap();
    let values: Vec<_> = prescale_signal
        .iter_changes()
        .map(|(time_idx, value)| format!("{time_idx}: {value}"))
        .collect();
    assert_eq!(values, ["0: 0000000000010100"]);
}

/// Reassembled bits can start after other signals have already changed.
#[test]
fn vcd_undo_bit_split_with_late_start() {
    let mut waves = read_from_reader(std::io::Cursor::new(SPLIT_VECTOR_LATE_VCD.to_string()))
        .expect("failed to parse");
    let bus = waves.hierarchy().lookup_var(&["top"], "bus").unwrap();
    let bus_signal_ref = waves.hierarchy()[bus].signal_ref();
    waves.load_signals(&[bus_signal_ref]);
    let bus_signal = waves.get_signal(bus_signal_ref).unwrap();
    let changes = bus_signal
        .iter_changes()
        .map(|(time_idx, value)| format!("{}: {value}", waves.time_table()[time_idx as usize]))
        .collect::<Vec<_>>();
    assert_eq!(changes, ["1: 00", "2: 11", "3: 00"]);
}

const SPLIT_VECTOR_LATE_VCD: &str = "\
$timescale 1 ns $end
$scope module top $end
$var wire 1 ! bus [1] $end
$var wire 1 \" bus [0] $end
$var wire 1 # clk $end
$upscope $end
$enddefinitions $end
#0
0#
#1
0!
0\"
#2
1!
1\"
#3
0!
0\"
#4
";

/// Issue reported by @neveltyc:
/// https://github.com/ekiwi/wellen/issues/124
#[test]
fn should_not_merge_non_bv_types() {
    let waves =
        read_from_reader(std::io::Cursor::new(ISSUE_124_VCD.to_string())).expect("failed to parse");
    let h = waves.hierarchy();
    let top = &h[h.scopes().next().unwrap()];
    let var_names: Vec<_> = top
        .vars(h)
        .map(|v| format!("{} [{}]", h[v].name(h), h[v].index().unwrap().lsb()))
        .collect();
    assert_eq!(var_names, ["update_dcc [0]", "update_dcc [1]"]);
}

const ISSUE_124_VCD: &str = "\
$timescale 1ns $end
$scope module top $end
$var event 1 ! update_dcc [0] $end
$var event 1 ! update_dcc [1] $end
$upscope $end
$enddefinitions $end
#0
1!
";

/// Issue reported by @neveltyc:
/// https://github.com/ekiwi/wellen/issues/137
#[test]
fn dumpall_after_time_0_is_ok() {
    let filename = "inputs/icarus/wellen-issue-137-icarus_dumpall.vcd";
    let mut waves = read(filename).expect("failed to parse");
    let cnt = waves.hierarchy().lookup_var(&["tb"], "cnt").unwrap();
    let cnt_signal_ref = waves.hierarchy()[cnt].signal_ref();
    waves.load_signals(&[cnt_signal_ref]);
    let cnt_signal = waves.get_signal(cnt_signal_ref).unwrap();
    let changes = cnt_signal
        .iter_changes()
        .map(|(time_idx, value)| format!("{}: {value}", waves.time_table()[time_idx as usize]))
        .collect::<Vec<_>>();
    assert_eq!(
        changes,
        [
            "0: 00000000",
            "5: 00000001",
            "15: 00000010",
            "25: 00000011",
            "35: 00000100",
            "45: 00000101",
            "55: 00000110",
            "65: 00000111",
            "75: 00001000",
        ],
        "cnt increments every 10 time units"
    );
}
