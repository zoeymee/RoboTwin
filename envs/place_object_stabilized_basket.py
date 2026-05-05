from ._base_task import Base_Task
from .utils import *
import sapien
import numpy as np


class place_object_stabilized_basket(Base_Task):
    """
    Bimanual asymmetric task: one arm stabilizes a light basket throughout
    the placement while the other arm picks an object and drops it inside.

    Difference from place_object_basket: the holding arm engages the basket
    BEFORE the object is moved and remains attached for every subsequent
    stage, instead of switching arms after release.
    """

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.manip_arm = ArmTag({0: "left", 1: "right"}[np.random.randint(0, 2)])
        self.stab_arm = self.manip_arm.opposite

        self.basket_name = "110_basket"
        self.basket_id = np.random.randint(0, 2)

        object_options = {
            "081_playingcards": [0, 1, 2],
            "057_toycar": [0, 1, 2, 3, 4, 5],
        }
        self.object_name = list(object_options.keys())[np.random.randint(0, 2)]
        self.object_id = int(np.random.choice(object_options[self.object_name]))

        # Basket on the stabilizer side, object on the manipulator side.
        if self.manip_arm == "right":
            basket_x = [-0.05, 0.0]
            object_x = [0.20, 0.25]
        else:
            basket_x = [0.0, 0.05]
            object_x = [-0.25, -0.20]

        self.basket = rand_create_actor(
            scene=self,
            modelname=self.basket_name,
            model_id=self.basket_id,
            xlim=basket_x,
            ylim=[-0.08, -0.05],
            qpos=[0.5, 0.5, 0.5, 0.5],
            convex=True,
        )
        self.object = rand_create_actor(
            scene=self,
            modelname=self.object_name,
            model_id=self.object_id,
            xlim=object_x,
            ylim=[-0.05, 0.05],
            rotate_rand=True,
            rotate_lim=[0, np.pi / 8, 0],
            qpos=[0.707225, 0.706849, -0.0100455, -0.00982061],
            convex=True,
        )

        # Light basket: a single-arm placement is likely to tip or push it.
        self.basket.set_mass(0.06)
        self.object.set_mass(0.01)

        self.basket_start_xy = np.array(self.basket.get_pose().p[:2])
        self.basket_start_z = self.basket.get_pose().p[2]
        self.object_start_z = self.object.get_pose().p[2]

        # 1.0 == perfectly upright; tracked across the entire episode.
        self._min_upright_dot = 1.0
        self._max_basket_drift = 0.0

        self.add_prohibit_area(self.object, padding=0.1)
        self.add_prohibit_area(self.basket, padding=0.05)

    def _record_basket_state(self):
        basket_axis = (
            self.basket.get_pose().to_transformation_matrix()[:3, :3]
            @ np.array([0, 1, 0])
        )
        upright_dot = float(np.dot(basket_axis, [0, 0, 1]))
        self._min_upright_dot = min(self._min_upright_dot, upright_dot)
        drift = float(
            np.linalg.norm(np.array(self.basket.get_pose().p[:2]) - self.basket_start_xy)
        )
        self._max_basket_drift = max(self._max_basket_drift, drift)

    def play_once(self):
        manip = self.manip_arm
        stab = self.stab_arm

        # Stage 1: both arms approach simultaneously.
        self.move(
            self.grasp_actor(self.basket, arm_tag=stab, pre_grasp_dis=0.08),
            self.grasp_actor(self.object, arm_tag=manip, pre_grasp_dis=0.08),
        )
        self._record_basket_state()

        # Stage 2: stabilizer holds (gripper close keeps prior grip),
        #          manipulator lifts object up.
        self.move(
            self.close_gripper(arm_tag=stab, pos=0.0),
            self.move_by_displacement(arm_tag=manip, z=0.15),
        )
        self._record_basket_state()

        # Stage 3: pick the closer functional point on the basket.
        f0 = np.array(self.basket.get_functional_point(0))
        f1 = np.array(self.basket.get_functional_point(1))
        manip_pose = self.get_arm_pose(arm_tag=manip)
        if np.linalg.norm(f0[:2] - manip_pose[:2]) < np.linalg.norm(f1[:2] - manip_pose[:2]):
            place_pose = f0.copy()
        else:
            place_pose = f1.copy()
        place_pose[3:] = (-1, 0, 0, 0) if manip == "left" else (0.05, 0, 0, 0.99)

        # Stage 4: stabilizer keeps holding, manipulator places.
        self.move(
            self.close_gripper(arm_tag=stab, pos=0.0),
            self.place_actor(
                self.object,
                arm_tag=manip,
                target_pose=place_pose,
                dis=0.03,
                is_open=False,
                constrain="free",
            ),
        )
        self._record_basket_state()

        if self.plan_success is False:
            # Recovery without ever releasing the stabilizer arm.
            self.plan_success = True
            place_pose[2] += 0.10
            self.move(
                self.close_gripper(arm_tag=stab, pos=0.0),
                self.move_to_pose(arm_tag=manip, target_pose=place_pose),
            )
            self.move(
                self.close_gripper(arm_tag=stab, pos=0.0),
                self.move_by_displacement(arm_tag=manip, z=-0.08),
            )
            self._record_basket_state()

        # Stage 5: manipulator releases while stabilizer still holds.
        self.move(
            self.close_gripper(arm_tag=stab, pos=0.0),
            self.open_gripper(arm_tag=manip),
        )
        self._record_basket_state()

        # Stage 6: manipulator retreats; stabilizer still holds.
        self.move(
            self.close_gripper(arm_tag=stab, pos=0.0),
            self.move_by_displacement(arm_tag=manip, z=0.10),
        )
        self._record_basket_state()

        self.info["info"] = {
            "{A}": f"{self.object_name}/base{self.object_id}",
            "{B}": f"{self.basket_name}/base{self.basket_id}",
            "{a}": str(manip),
            "{b}": str(stab),
        }
        return self.info

    def check_success(self):
        self._record_basket_state()

        object_p = self.object.get_pose().p
        basket_p = self.basket.get_pose().p

        object_in_basket = (
            self.check_actors_contact(self.object_name, self.basket_name)
            and not self.check_actors_contact(self.object_name, "table")
        )
        basket_upright = self._min_upright_dot > 0.85
        basket_did_not_drift = self._max_basket_drift < 0.06
        object_close_to_basket = (
            float(np.linalg.norm(np.array(object_p[:2]) - np.array(basket_p[:2]))) < 0.10
        )
        self.last_check_info = {
            "object_in_basket": bool(object_in_basket),
            "basket_upright": bool(basket_upright),
            "basket_did_not_drift": bool(basket_did_not_drift),
            "object_close_to_basket": bool(object_close_to_basket),
            "min_upright_dot": float(self._min_upright_dot),
            "max_basket_drift": float(self._max_basket_drift),
        }
        return (
            object_in_basket
            and basket_upright
            and basket_did_not_drift
            and object_close_to_basket
        )
