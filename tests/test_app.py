"""Exercise a complete Streamlit session with the card engine."""
import unittest
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_saved_pre_upgrade_settings_recover(self):
        from bankroll_sim import SimParams, simulate
        old = SimParams(10, 50, .75, 100, 20, 42, n_trajectories=50, session_hours=.25)
        before = simulate(old)
        path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(path), default_timeout=90)
        app.session_state["completed"] = (SimpleNamespace(**vars(old)), before)
        app.run()
        self.assertFalse(app.exception)
        params, result = app.session_state["completed"]
        self.assertEqual(params.table_minimum, 10)
        self.assertEqual(len(result.sample_paths), 100)
        self.assertTrue((result.sample_paths[:50] == before.sample_paths).all())
        self.assertTrue((result.ending_bankroll == before.ending_bankroll).all())

    def test_render_validation_timing_and_exports(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(path), default_timeout=90).run()
        self.assertFalse(app.exception)
        p, result = app.session_state["completed"]
        self.assertEqual(p.max_hands, 320)
        self.assertEqual(p.sims, 1000)
        self.assertTrue(0 < result.ruined.sum() < p.sims)
        self.assertEqual(app.sidebar.slider[0].value, 200)
        self.assertEqual(app.sidebar.slider[0].max, 1000)
        app.sidebar.slider[0].set_value(750).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.slider[0].value, 750)
        self.assertIs(app.session_state["completed"][1], result)
        self.assertFalse(app.info)
        self.assertEqual([t.label for t in app.tabs], ["Survival", "Bankroll", "Round stats"])
        app.radio[0].set_value(0).run()
        self.assertFalse(app.exception)
        app.number_input(key="cash").set_value(18.75).run()
        self.assertTrue(any("Inputs changed" in item.value for item in app.info))
        self.assertEqual(app.session_state["completed"][0].bankroll, 500)
        app.button(key="run").click().run()
        self.assertFalse(app.exception)
        p, result = app.session_state["completed"]
        self.assertEqual(result.hands_played_total, 0)
        self.assertTrue((result.sample_paths == 18.75).all())
        self.assertEqual(result.ruined.sum(), p.sims)
        app.number_input(key="unit").set_value(25.01).run()
        self.assertTrue(app.error)
        self.assertEqual(app.session_state["completed"][0].bet, 25)
        app.number_input(key="unit").set_value(37.50)
        app.number_input(key="cash").set_value(750.)
        app.number_input(key="pace").set_value(.54)
        app.number_input(key="hours").set_value(2.25)
        app.selectbox(key="trials").set_value(100)
        app.button(key="run").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["completed"][0].max_hands, 250)
        self.assertEqual(app.sidebar.slider[0].value, 100)
        self.assertEqual(app.sidebar.slider[0].max, 100)
        app.button(key="prepare").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.session_state["book"].startswith(b"PK"))
        app.number_input(key="hours").set_value(.25)
        app.number_input(key="pace").set_value(15.)
        app.button(key="run").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["completed"][1].ruined.sum(), 0)
        self.assertNotIn("book", app.session_state)
        app.number_input(key="unit").set_value(10.)
        app.number_input(key="cash").set_value(50.)
        app.button(key="run").click().run()
        self.assertEqual(app.session_state["completed"][0].table_minimum, 10.)
        self.assertFalse(app.error)
        app.number_input(key="pace").set_value(16.).run()
        self.assertTrue(app.error)
        app.number_input(key="pace").set_value(.1)
        app.number_input(key="hours").set_value(48.)
        app.selectbox(key="trials").set_value(10000).run()
        self.assertTrue(app.error)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
