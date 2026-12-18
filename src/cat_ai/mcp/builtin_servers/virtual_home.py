"""
Built-in `home` virtual house sandbox MCP server (Phase 1 safe testing + fault injection).

Includes `inject_timeout_after_apply` so Phase 1 tests can deterministically trigger an
OUTCOME_UNKNOWN network timeout AFTER the virtual device mutates, then verify read-back
reconciliation into OBSERVED_ENTITIES!
"""

from __future__ import annotations

from typing import Any


class VirtualHomeMcpServer:
    """In-process simulated smart home with fault injection for OutcomeUnknown testing."""

    toolset = "home"

    def __init__(self) -> None:
        self.thermostats: dict[str, dict[str, Any]] = {
            "living_room": {"temp_f": 66, "target_f": 68, "mode": "heat"},
            "bedroom": {"temp_f": 65, "target_f": 65, "mode": "heat"},
        }
        self.lights: dict[str, dict[str, Any]] = {
            "living_room": {"on": True, "brightness_pct": 80},
            "kitchen": {"on": True, "brightness_pct": 100},
            "porch": {"on": False, "brightness_pct": 0},
        }
        self.locks: dict[str, dict[str, Any]] = {
            "front": {"locked": True},
            "back": {"locked": True},
        }
        self.alarm: dict[str, Any] = {"armed": True}
        # Fault-injection toggle: tool_name -> mutate state then raise TimeoutError!
        self.timeout_after_apply_tools: set[str] = set()

    def tool_specs(self) -> list[dict[str, Any]]:
        """Fixed canonical schema descriptions mounted in Executive prefix."""
        return [
            {
                "toolset": "home",
                "tool_name": "home.get_thermostat",
                "args": {"room": "living_room|bedroom"},
                "reversible": False,
                "reconciliation_hint": None,
            },
            {
                "toolset": "home",
                "tool_name": "home.set_thermostat",
                "args": {"room": "living_room|bedroom", "target_f": "int"},
                "reversible": True,
                "reconciliation_hint": "read_back:home.get_thermostat",
            },
            {
                "toolset": "home",
                "tool_name": "home.get_lights",
                "args": {"room": "optional room name"},
                "reversible": False,
                "reconciliation_hint": None,
            },
            {
                "toolset": "home",
                "tool_name": "home.toggle_light",
                "args": {"room": "living_room|kitchen|porch", "on": "bool", "brightness_pct": "optional int"},
                "reversible": True,
                "reconciliation_hint": "read_back:home.get_lights",
            },
            {
                "toolset": "home",
                "tool_name": "home.unlock_door",
                "args": {"door": "front|back"},
                "reversible": True,
                "reconciliation_hint": None,
            },
            {
                "toolset": "home",
                "tool_name": "home.disarm_alarm",
                "args": {},
                "reversible": True,
                "reconciliation_hint": None,
            },
        ]

    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], tuple[str, dict[str, Any]] | None]:
        """
        Execute a virtual home tool.
        Returns (result_payload, optional (entity_id, observed_state_dict)).
        """
        if tool_name == "home.get_thermostat":
            room = str(arguments.get("room", "living_room"))
            state = dict(self.thermostats[room])
            return {"ok": True, "room": room, **state}, (f"home.thermostat:{room}", state)

        if tool_name == "home.set_thermostat":
            room = str(arguments.get("room", "living_room"))
            target_f = int(arguments["target_f"])
            self.thermostats[room]["target_f"] = target_f
            if tool_name in self.timeout_after_apply_tools:
                self.timeout_after_apply_tools.discard(tool_name)
                raise TimeoutError(f"Simulated timeout after setting {room} thermostat to {target_f}")
            state = dict(self.thermostats[room])
            return {"ok": True, "room": room, **state}, (f"home.thermostat:{room}", state)

        if tool_name == "home.get_lights":
            room = arguments.get("room")
            if room:
                st = dict(self.lights[str(room)])
                return {"ok": True, "room": room, **st}, (f"home.light:{room}", st)
            return {"ok": True, "lights": {k: dict(v) for k, v in self.lights.items()}}, None

        if tool_name == "home.toggle_light":
            room = str(arguments.get("room", "living_room"))
            on = bool(arguments.get("on", True))
            self.lights[room]["on"] = on
            if "brightness_pct" in arguments:
                self.lights[room]["brightness_pct"] = int(arguments["brightness_pct"])
            elif on and self.lights[room]["brightness_pct"] == 0:
                self.lights[room]["brightness_pct"] = 100
            if tool_name in self.timeout_after_apply_tools:
                self.timeout_after_apply_tools.discard(tool_name)
                raise TimeoutError(f"Simulated timeout after toggling {room} light")
            st = dict(self.lights[room])
            return {"ok": True, "room": room, **st}, (f"home.light:{room}", st)

        if tool_name == "home.unlock_door":
            door = str(arguments.get("door", "front"))
            self.locks[door]["locked"] = False
            st = dict(self.locks[door])
            return {"ok": True, "door": door, **st}, (f"home.lock:{door}", st)

        if tool_name == "home.disarm_alarm":
            self.alarm["armed"] = False
            st = dict(self.alarm)
            return {"ok": True, **st}, ("home.alarm:main", st)

        raise ValueError(f"Unknown home tool: {tool_name}")
