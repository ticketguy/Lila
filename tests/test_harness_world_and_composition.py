import subprocess
import unittest
from unittest import mock

from src.harness.composition import (
    CapabilityCompositionEngine,
    CompositeStep,
    CompositeWorkflow,
    WorkflowValidationError,
)
from src.harness.tools import ToolResult
from src.harness.world_model import (
    EnvironmentEdge,
    EnvironmentNode,
    EnvironmentalWorldModel,
)


class EnvironmentalWorldModelTests(unittest.TestCase):
    def test_hardware_discovery_and_progressive_capability_disclosure(self) -> None:
        wm = EnvironmentalWorldModel()
        refresh_report = wm.refresh()
        self.assertEqual(refresh_report["local_host"]["status"], "ok")
        machines = wm.list_nodes(kind="machine")
        self.assertTrue(machines)
        os_nodes = wm.list_nodes(kind="os")
        self.assertTrue(os_nodes)

        arduino = wm.discover_device({
            "device_id": "arduino-uno-1",
            "name": "Arduino Uno R3",
            "arch": "avr-atmega328p",
            "memory": {"flash_kb": 32, "sram_kb": 2, "eeprom_kb": 1},
            "interfaces": ["uart", "spi", "i2c"],
            "gpio": {"digital_pins": 14, "analog_pins": 6, "pwm_pins": 6},
            "firmware": {"bootloader": "optiboot", "version": "1.8.19"},
            "port": "/dev/ttyACM0",
            "supported_ops": ["gpio_read", "gpio_write", "pwm_set", "adc_read", "serial_write"],
        })
        self.assertEqual(arduino.node_id, "arduino-uno-1")
        self.assertEqual(arduino.kind, "device")
        self.assertEqual(arduino.attributes["arch"], "avr-atmega328p")
        self.assertEqual(arduino.attributes["gpio"]["digital_pins"], 14)

        # Direct disclosure returns only the device's own operations.
        direct_ops = wm.query_possible_operations("arduino-uno-1")
        self.assertEqual(direct_ops["node_id"], "arduino-uno-1")
        op_names = [op["name"] for op in direct_ops["operations"]]
        self.assertEqual(
            op_names,
            ["gpio_read", "gpio_write", "pwm_set", "adc_read", "serial_write"],
        )
        self.assertEqual(direct_ops["related_nodes"], [])
        self.assertEqual(
            direct_ops["operations"][0]["device_context"]["arch"],
            "avr-atmega328p",
        )

        # Progressive disclosure from machine includes attached Arduino when include_related=True.
        host_id = machines[0].node_id
        host_direct = wm.query_possible_operations(host_id, include_related=False)
        self.assertNotIn("gpio_write", [o["name"] for o in host_direct["operations"]])

        host_expanded = wm.query_possible_operations(host_id, include_related=True)
        expanded_names = [o["name"] for o in host_expanded["operations"]]
        self.assertIn("gpio_write", expanded_names)
        self.assertTrue(
            any(r["node_id"] == "arduino-uno-1" and r["rel"] == "attached_device"
                for r in host_expanded["related_nodes"])
        )

    def test_graph_relationships_custom_probe_and_serialization(self) -> None:
        wm = EnvironmentalWorldModel(register_default_probes=False)
        wm.upsert_node(EnvironmentNode(
            node_id="host-1",
            kind="machine",
            name="workstation",
            attributes={"arch": "x86_64"},
            capabilities=["inspect_host"],
        ))
        wm.upsert_node(EnvironmentNode(
            node_id="svc-1",
            kind="service",
            name="telemetry-broker",
            attributes={"port": 8080},
            capabilities=["publish_metric", "query_metric"],
        ))
        wm.upsert_node(EnvironmentNode(
            node_id="net-1",
            kind="network",
            name="lan-subnet",
            attributes={"cidr": "192.168.1.0/24"},
            capabilities=["scan_subnet"],
        ))
        wm.add_edge("host-1", "hosts_service", "svc-1")
        wm.add_edge("host-1", "connected_to", "net-1")

        # Register a failing probe and a healthy probe; refresh must remain resilient.
        wm.register_probe("broken_probe", lambda _w: (_ for _ in ()).throw(RuntimeError("probe down")))
        wm.register_probe("mcu_probe", lambda: {
            "devices": [{
                "device_id": "esp32-lab",
                "name": "ESP32-S3",
                "arch": "xtensa-lx7",
                "interfaces": ["wifi", "ble", "i2c"],
                "supported_ops": ["wifi_scan", "gpio_write"],
                "host_id": "host-1",
            }]
        })
        report = wm.refresh()
        self.assertEqual(report["broken_probe"]["status"], "error")
        self.assertEqual(report["mcu_probe"]["status"], "ok")

        attached = wm.neighbors("host-1", rel="attached_device", direction="out")
        self.assertEqual([n.node_id for n in attached], ["esp32-lab"])

        # Round-trip serialization preserves nodes, attributes, capabilities, and edges.
        payload = wm.to_dict()
        restored = EnvironmentalWorldModel.from_dict(payload)
        self.assertEqual(len(restored.list_nodes()), len(wm.list_nodes()))
        self.assertEqual(
            {(e.src_id, e.rel, e.dst_id) for e in restored.get_edges()},
            {(e.src_id, e.rel, e.dst_id) for e in wm.get_edges()},
        )
        restored_esp = restored.get_node("esp32-lab")
        self.assertIsNotNone(restored_esp)
        self.assertEqual(restored_esp.attributes["arch"], "xtensa-lx7")
        self.assertIn("wifi_scan", restored_esp.capabilities)

        with self.assertRaises(ValueError):
            EnvironmentNode(node_id="bad", kind="invalid_kind", name="bad")

    def test_usb_phone_and_mcu_probe_discovery_and_resilience(self) -> None:
        lsusb_out = (
            "Bus 001 Device 001: ID 1d6b:0002 Linux Foundation 2.0 root hub\n"
            "Bus 001 Device 004: ID 2341:0043 Arduino SA Uno R3 (CDC ACM)\n"
            "Bus 001 Device 005: ID 18d1:4ee7 Google Inc. Nexus/Pixel Device (charging + debug)\n"
        )
        adb_out = (
            "List of devices attached\n"
            "9A1234567890           device usb:1-1 product:panther model:Pixel_7 device:panther transport_id:1\n"
        )

        def fake_which(cmd: str):
            if cmd in ("lsusb", "adb"):
                return f"/usr/bin/{cmd}"
            return None

        def fake_run(argv, **kwargs):
            self.assertLessEqual(kwargs.get("timeout", 99), 1.5)
            exe = argv[0]
            if exe.endswith("lsusb"):
                return subprocess.CompletedProcess(argv, 0, stdout=lsusb_out, stderr="")
            if exe.endswith("adb"):
                return subprocess.CompletedProcess(argv, 0, stdout=adb_out, stderr="")
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="not found")

        serial_ports = [
            {
                "port": "/dev/ttyACM0",
                "description": "Arduino Uno R3",
                "hwid": "USB VID:PID=2341:0043",
                "serial_number": "ARDUINO-001",
            }
        ]

        with (
            mock.patch("src.harness.world_model.shutil.which", side_effect=fake_which),
            mock.patch("src.harness.world_model.subprocess.run", side_effect=fake_run),
            mock.patch("src.harness.world_model._detect_usb_serial_ports", return_value=serial_ports),
            mock.patch("src.harness.world_model._detect_mtp_and_usb_mounts", return_value=[]),
        ):
            wm = EnvironmentalWorldModel()
            report = wm.refresh()
            self.assertEqual(report["usb_phone_mcu"]["status"], "ok")
            self.assertEqual(report["usb_phone_mcu"]["output"]["adb_devices"], 1)
            self.assertEqual(report["usb_phone_mcu"]["output"]["usb_devices"], 2)
            self.assertEqual(report["usb_phone_mcu"]["output"]["serial_mcus"], 1)

            phone = wm.get_node("device:adb:9a1234567890")
            self.assertIsNotNone(phone)
            self.assertEqual(phone.kind, "device")
            self.assertEqual(phone.attributes["transport"], "adb")
            self.assertEqual(phone.attributes["serial"], "9A1234567890")
            self.assertEqual(phone.attributes["model"], "Pixel 7")
            self.assertEqual(phone.attributes["arch"], "arm64")
            self.assertIn("device.inspect", phone.capabilities)
            self.assertIn("adb.status", phone.capabilities)
            self.assertIn("adb.shell", phone.attributes["oia_approval_required_for"])

            mcu = wm.get_node("device:serial:dev-ttyacm0")
            self.assertIsNotNone(mcu)
            self.assertEqual(mcu.kind, "device")
            self.assertEqual(mcu.attributes["transport"], "usb_serial")
            self.assertEqual(mcu.attributes["arch"], "avr")
            self.assertIn("device.inspect", mcu.capabilities)
            self.assertIn("serial.read", mcu.capabilities)
            self.assertIn("serial.write", mcu.attributes["oia_approval_required_for"])

        # Absent tools / timeouts must not fail refresh
        with (
            mock.patch("src.harness.world_model.shutil.which", return_value="/usr/bin/adb"),
            mock.patch(
                "src.harness.world_model.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="adb", timeout=1.5),
            ),
            mock.patch("src.harness.world_model._detect_usb_serial_ports", return_value=[]),
            mock.patch("src.harness.world_model._detect_mtp_and_usb_mounts", return_value=[]),
        ):
            wm_resilient = EnvironmentalWorldModel()
            resilient_report = wm_resilient.refresh()
            self.assertEqual(resilient_report["usb_phone_mcu"]["status"], "ok")
            self.assertEqual(resilient_report["usb_phone_mcu"]["output"]["adb_devices"], 0)


class CapabilityCompositionEngineTests(unittest.TestCase):
    def test_three_step_workflow_passes_structured_outputs(self) -> None:
        engine = CapabilityCompositionEngine()

        # Intentionally declare step_3 before step_2 to verify topological ordering.
        workflow = CompositeWorkflow(
            workflow_id="wf-mcu-blink",
            name="Flash and Verify MCU Pin",
            version="1.0.0",
            description="Select port, configure pin, and read back telemetry.",
            steps=[
                CompositeStep(
                    step_id="step1_probe",
                    tool_name="mcu_select",
                    static_args={"board": "arduino-uno"},
                    input_bindings={"port": "$ctx.serial_port"},
                    output_contract={
                        "required_keys": ["device_id", "port"],
                        "types": {"device_id": "str", "port": "str"},
                    },
                    rollback_tool="mcu_release",
                    rollback_args={"device_id": "$prev.step1_probe.device_id"},
                ),
                CompositeStep(
                    step_id="step3_verify",
                    tool_name="gpio_read",
                    static_args={"pin": 13},
                    input_bindings={"device_id": "$prev.step2_write.device_id"},
                    output_contract={
                        "required_keys": ["pin", "level"],
                        "equals": {"level": 1},
                    },
                ),
                CompositeStep(
                    step_id="step2_write",
                    tool_name="gpio_write",
                    static_args={"pin": 13, "level": 1},
                    input_bindings={"device_id": "$prev.step1_probe.device_id"},
                    output_contract={
                        "required_keys": ["device_id", "applied"],
                        "types": {"applied": "bool"},
                    },
                    rollback_tool="gpio_write",
                    rollback_args={"device_id": "$prev.step1_probe.device_id", "pin": 13, "level": 0},
                ),
            ],
        )

        call_log = []

        def fake_runner(tool_name: str, args: dict):
            call_log.append((tool_name, dict(args)))
            if tool_name == "mcu_select":
                return ToolResult(
                    success=True,
                    output="selected",
                    data={"device_id": "arduino-uno-1", "port": args["port"]},
                )
            if tool_name == "gpio_write":
                return {
                    "success": True,
                    "data": {"device_id": args["device_id"], "applied": True},
                }
            if tool_name == "gpio_read":
                return ToolResult(
                    success=True,
                    output="read ok",
                    data={"device_id": args["device_id"], "pin": args["pin"], "level": 1},
                )
            raise AssertionError(f"Unexpected tool: {tool_name}")

        result = engine.execute(workflow, fake_runner, context={"serial_port": "/dev/ttyACM0"})
        self.assertTrue(result.success)
        self.assertFalse(result.rolled_back)
        self.assertEqual(result.completed_steps, ["step1_probe", "step2_write", "step3_verify"])
        self.assertEqual(
            [c[0] for c in call_log],
            ["mcu_select", "gpio_write", "gpio_read"],
        )
        self.assertEqual(call_log[1][1]["device_id"], "arduino-uno-1")
        self.assertEqual(call_log[2][1]["device_id"], "arduino-uno-1")
        self.assertEqual(result.outputs["step3_verify"]["level"], 1)

    def test_rollback_on_step3_failure_and_contract_violation(self) -> None:
        engine = CapabilityCompositionEngine()
        workflow = CompositeWorkflow(
            workflow_id="wf-rollback",
            name="Three-Step With Rollback",
            version="1.0.0",
            steps=[
                CompositeStep(
                    step_id="s1",
                    tool_name="alloc_session",
                    static_args={"target": "sensor-bus"},
                    output_contract={"required_keys": ["session_id"]},
                    rollback_tool="close_session",
                    rollback_args={"session_id": "$prev.s1.session_id"},
                ),
                CompositeStep(
                    step_id="s2",
                    tool_name="enable_power",
                    input_bindings={"session_id": "$prev.s1.session_id"},
                    output_contract={"required_keys": ["rail", "voltage"]},
                    rollback_tool="disable_power",
                    rollback_args={"session_id": "$prev.s1.session_id", "rail": "3v3"},
                ),
                CompositeStep(
                    step_id="s3",
                    tool_name="calibrate_sensor",
                    input_bindings={"session_id": "$prev.s1.session_id"},
                    output_contract={
                        "required_keys": ["calibrated"],
                        "equals": {"calibrated": True},
                    },
                ),
            ],
        )

        # Case 1: Step 3 fails execution -> s2 then s1 rolled back in reverse order.
        exec_calls = []

        def runner_fail(tool_name: str, args: dict):
            exec_calls.append((tool_name, dict(args)))
            if tool_name == "alloc_session":
                return ToolResult(success=True, output="ok", data={"session_id": "sess-99"})
            if tool_name == "enable_power":
                return ToolResult(success=True, output="ok", data={"rail": "3v3", "voltage": 3.3})
            if tool_name == "calibrate_sensor":
                return ToolResult(success=False, output="", error="I2C NACK")
            return ToolResult(success=True, output="rolled back")

        res_fail = engine.execute(workflow, runner_fail)
        self.assertFalse(res_fail.success)
        self.assertTrue(res_fail.rolled_back)
        self.assertEqual(res_fail.failed_step_id, "s3")
        self.assertIn("I2C NACK", res_fail.error or "")
        self.assertEqual(
            [r.step_id for r in res_fail.rollback_results],
            ["s2", "s1"],
        )
        self.assertEqual(
            [c[0] for c in exec_calls],
            ["alloc_session", "enable_power", "calibrate_sensor", "disable_power", "close_session"],
        )
        self.assertEqual(exec_calls[4][1]["session_id"], "sess-99")

        # Case 2: Step 3 returns success=True but violates output_contract -> reverse rollback.
        contract_calls = []

        def runner_bad_contract(tool_name: str, args: dict):
            contract_calls.append((tool_name, dict(args)))
            if tool_name == "alloc_session":
                return {"success": True, "data": {"session_id": "sess-100"}}
            if tool_name == "enable_power":
                return {"success": True, "data": {"rail": "3v3", "voltage": 3.3}}
            if tool_name == "calibrate_sensor":
                return {"success": True, "data": {"calibrated": False}}
            return {"success": True, "data": {}}

        res_contract = engine.execute(workflow, runner_bad_contract)
        self.assertFalse(res_contract.success)
        self.assertTrue(res_contract.rolled_back)
        self.assertEqual(res_contract.failed_step_id, "s3")
        self.assertIn("output contract violated", res_contract.error or "")
        self.assertEqual([r.step_id for r in res_contract.rollback_results], ["s2", "s1"])

    def test_validation_rejects_cycles_missing_bindings_and_self_modification(self) -> None:
        engine = CapabilityCompositionEngine()

        # Cycle detection
        cyclic = CompositeWorkflow(
            workflow_id="wf-cycle",
            name="Cyclic",
            steps=[
                CompositeStep(step_id="a", tool_name="t1", input_bindings={"x": "$prev.b.y"}),
                CompositeStep(step_id="b", tool_name="t2", input_bindings={"y": "$prev.a.x"}),
            ],
        )
        with self.assertRaises(WorkflowValidationError):
            engine.validate(cyclic)

        # Missing upstream step binding
        missing_dep = CompositeWorkflow(
            workflow_id="wf-missing",
            name="Missing",
            steps=[
                CompositeStep(step_id="a", tool_name="t1", input_bindings={"x": "$prev.ghost.val"}),
            ],
        )
        with self.assertRaises(WorkflowValidationError):
            engine.validate(missing_dep)

        # Privileged code self-modification (blocked tool and protected path)
        self_mod_tool = CompositeWorkflow(
            workflow_id="wf-self-mod",
            name="SelfMod",
            steps=[CompositeStep(step_id="a", tool_name="modify_harness", static_args={})],
        )
        with self.assertRaises(WorkflowValidationError):
            engine.validate(self_mod_tool)

        protected_write = CompositeWorkflow(
            workflow_id="wf-protected-path",
            name="ProtectedWrite",
            steps=[
                CompositeStep(
                    step_id="a",
                    tool_name="file_write",
                    static_args={"path": "source/src/harness/composition.py", "content": "hack"},
                )
            ],
        )
        with self.assertRaises(WorkflowValidationError):
            engine.validate(protected_write)


if __name__ == "__main__":
    unittest.main()
