from ._base_task import Base_Task
from .utils import *
import sapien
import numpy as np


class open_microwave_place_food(Base_Task):
    """
    Bimanual asymmetric task: the left arm opens a microwave door and HOLDS
    it open via a zero-displacement grasp on the door's inner edge while the
    right arm picks a food item from the table and places it inside the
    cavity.
    """

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.holder_arm = ArmTag("left")
        self.placer_arm = ArmTag("right")

        # Microwave: identical placement to envs/open_microwave.py.
        self.model_name = "044_microwave"
        self.model_id = np.random.randint(0, 2)
        self.microwave = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.12, -0.02],
            ylim=[0.15, 0.20],
            zlim=[0.8, 0.8],
            qpos=[0.707, 0, 0, 0.707],
            fix_root_link=True,
        )
        self.microwave.set_mass(0.01)
        self.microwave.set_properties(0.0, 0.0)

        # Food sits on the right side of the table, well clear of microwave.
        food_options = {
            "035_apple": [0],
            "075_bread": [0, 1, 2, 3],
        }
        self.food_name = list(food_options.keys())[np.random.randint(0, 2)]
        self.food_id = int(np.random.choice(food_options[self.food_name]))
        self.food = rand_create_actor(
            scene=self,
            modelname=self.food_name,
            model_id=self.food_id,
            xlim=[0.10, 0.20],
            ylim=[-0.05, 0.05],
            qpos=[1, 0, 0, 0],
            convex=True,
        )
        self.food.set_mass(0.02)

        self.add_prohibit_area(self.microwave)
        self.add_prohibit_area(self.food, padding=0.05)

        self.food_start_z = self.food.get_pose().p[2]
        self._min_door_open_after_open = 1.0

    def _door_open_ratio(self):
        limits = self.microwave.get_qlimits()
        qpos = self.microwave.get_qpos()
        denom = limits[0][1] if abs(limits[0][1]) > 1e-6 else 1.0
        return float(qpos[0] / denom)

    def _record_door(self):
        r = self._door_open_ratio()
        if r < self._min_door_open_after_open:
            self._min_door_open_after_open = r

    def _open_door_routine(self, arm_tag):
        # Identical structure to envs/open_microwave.play_once.
        self.move(self.grasp_actor(
            self.microwave, arm_tag=arm_tag,
            pre_grasp_dis=0.08, contact_point_id=0,
        ))

        limits = self.microwave.get_qlimits()
        target = 0.6 * limits[0][1]

        start_qpos = self.microwave.get_qpos()[0]
        for _ in range(50):
            self.move(self.grasp_actor(
                self.microwave, arm_tag=arm_tag,
                pre_grasp_dis=0.0, grasp_dis=0.0,
                contact_point_id=4,
            ))
            new_qpos = self.microwave.get_qpos()[0]
            if new_qpos - start_qpos <= 0.001:
                break
            start_qpos = new_qpos
            if not self.plan_success:
                break
            if new_qpos >= target:
                break

        if not self.plan_success or self.microwave.get_qpos()[0] < target:
            # Fallback path mirrored from open_microwave.
            self.plan_success = True
            self.move(self.open_gripper(arm_tag=arm_tag))
            self.move(self.move_by_displacement(arm_tag=arm_tag, y=-0.05, z=0.05))
            self.move(self.grasp_actor(
                self.microwave, arm_tag=arm_tag, contact_point_id=1,
            ))
            self.move(self.grasp_actor(
                self.microwave, arm_tag=arm_tag,
                pre_grasp_dis=0.02, contact_point_id=1,
            ))
            start_qpos = self.microwave.get_qpos()[0]
            for _ in range(30):
                self.move(self.grasp_actor(
                    self.microwave, arm_tag=arm_tag,
                    pre_grasp_dis=0.0, grasp_dis=0.0,
                    contact_point_id=2,
                ))
                new_qpos = self.microwave.get_qpos()[0]
                if new_qpos - start_qpos <= 0.001:
                    break
                start_qpos = new_qpos
                if not self.plan_success:
                    break
                if new_qpos >= target:
                    break

    def play_once(self):
        L = self.holder_arm
        R = self.placer_arm

        # Stage 1: open the door (single arm, mirrors open_microwave).
        self._open_door_routine(arm_tag=L)
        self._record_door()

        # Stages 2-7: re-issue a zero-displacement grasp on the door inner
        # edge each turn so the holder arm stays put while the right arm
        # works.
        def hold():
            return self.grasp_actor(
                self.microwave, arm_tag=L,
                pre_grasp_dis=0.0, grasp_dis=0.0, contact_point_id=4,
            )

        # Stage 2: holder keeps holding, placer approaches food.
        self.move(hold(), self.grasp_actor(self.food, arm_tag=R, pre_grasp_dis=0.06))
        self._record_door()

        # Stage 3: holder holds, placer lifts food.
        self.move(hold(), self.move_by_displacement(arm_tag=R, z=0.18))
        self._record_door()

        # Stage 4: holder holds, placer transports food into the cavity.
        microwave_p = self.microwave.get_pose().p
        place_pose = [
            microwave_p[0] + 0.02,
            microwave_p[1] + 0.0,
            microwave_p[2] + 0.05,
            0.0, 1.0, 0.0, 0.0,
        ]
        self.move(
            hold(),
            self.place_actor(
                self.food,
                arm_tag=R,
                target_pose=place_pose,
                dis=0.03,
                is_open=False,
                constrain="free",
            ),
        )
        self._record_door()

        if self.plan_success is False:
            self.plan_success = True
            place_pose[2] += 0.05
            self.move(hold(), self.move_to_pose(arm_tag=R, target_pose=place_pose))
            self.move(hold(), self.move_by_displacement(arm_tag=R, z=-0.04))
            self._record_door()

        # Stage 5: holder still holds; placer releases food.
        self.move(hold(), self.open_gripper(arm_tag=R))
        self._record_door()

        # Stage 6: placer retreats out of the cavity; holder still holds.
        self.move(hold(), self.move_by_displacement(arm_tag=R, x=0.06, z=0.08))
        self._record_door()

        self.info["info"] = {
            "{A}": f"{self.model_name}/base{self.model_id}",
            "{B}": f"{self.food_name}/base{self.food_id}",
            "{a}": str(L),
            "{b}": str(R),
        }
        return self.info

    def check_success(self):
        self._record_door()

        door_open_throughout = self._min_door_open_after_open >= 0.5

        food_in_microwave = (
            self.check_actors_contact(self.food_name, self.model_name)
            and not self.check_actors_contact(self.food_name, "table")
        )

        food_lifted = (self.food.get_pose().p[2] - self.food_start_z) > 0.02

        self.last_check_info = {
            "door_open_throughout": bool(door_open_throughout),
            "food_in_microwave": bool(food_in_microwave),
            "food_lifted": bool(food_lifted),
            "min_door_open_ratio": float(self._min_door_open_after_open),
        }
        return door_open_throughout and food_in_microwave and food_lifted
