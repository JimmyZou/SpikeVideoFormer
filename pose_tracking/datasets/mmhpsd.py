import os
import numpy as np
import cv2
from torch.utils.data import Dataset
import joblib
import torch
import sys

sys.path.append("..")
from datasets.SMPL import SMPL
from datasets.util import projection_np
from datasets.data_transforms import (
    get_aug_config,
    generate_patch_image,
    trans_point2d,
    estimate_translation_np,
    rotate_2d_matrix,
)

# [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
# FLIP_IDX = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22]


class MMHPSDataset(Dataset):
    def __init__(
        self,
        data_dir="./data",
        smpl_dir="SMPL_MALE.pkl",
        mode="train",
        num_steps=64,
        max_gap=4,
        channel=3,  # default 3 to fit the pretrained backbone input channel
        img_size=256,
        modality="events",
        augmentation=False,
        use_synthesis=False,
    ):
        self.data_dir = data_dir
        self.mode = mode
        self.num_steps = num_steps
        self.max_gap = max_gap
        self.img_size = img_size
        self.channel = channel
        self.cam_intr = np.array([1679.3, 1679.3, 641, 641]) * self.img_size / 1280.0
        assert modality in ["events", "img", "all"]
        self.modality = modality
        self.all_clips = self.obtain_all_clips()
        self.aug = augmentation
        self.use_synthesis = use_synthesis

        self.mean = np.array([123.675, 116.28, 103.53])
        self.std = np.array([58.395, 57.12, 57.375])

        self.device = torch.device("cpu")
        self.smplmodel = SMPL(smpl_dir, self.num_steps + 1).to(self.device)

    def __len__(self):
        return len(self.all_clips)

    def __getitem__(self, idx):
        dataset_name, action, frame_idx, _ = self.all_clips[idx]
        if self.mode == "train":
            gap = np.random.randint(1, self.max_gap)
        else:
            gap = 2

        if self.aug:
            # get augmentation configuration
            rot, do_flip, bbx, scale, trans2d = get_aug_config(
                (self.img_size, self.img_size), (self.img_size, self.img_size)
            )
            # print(rot, do_flip, bbx, scale, trans2d)
        else:
            do_flip = False

        events, imgs, joints3d, joints2d, trans, theta, beta = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for t in range(self.num_steps):
            idx = frame_idx + t * gap

            # load pose: joints3d=joints3d, joints2d=joints2d, trans=trans, body_pose=theta, beta=beta
            if do_flip:
                pose_t = np.load(
                    "{}/mmhpsd_events/{}/poses_flip/pose_{:04d}.npz".format(
                        self.data_dir, action, idx
                    )
                )
            else:
                pose_t = np.load(
                    "{}/mmhpsd_events/{}/poses/pose_{:04d}.npz".format(
                        self.data_dir, action, idx
                    )
                )
            joints3d.append(pose_t["joints3d"])  # [24, 3]
            joints2d.append(pose_t["joints2d"][:, 0:2])  # [24, 3]
            trans.append(pose_t["trans"])  # [1, 3]
            theta.append(pose_t["body_pose"])  # [1, 72]
            beta.append(pose_t["beta"])  # [1, 10]

            if self.modality == "img" or self.modality == "all":
                img_name = "{}/mmhpsd_grayscale_img/{}/imgs/fullpic{:04d}.jpg".format(
                    self.data_dir, action, idx
                )
                img = cv2.imread(img_name)[:, :, ::-1]
                if img.shape[0] != self.img_size:
                    img = cv2.resize(img, (self.img_size, self.img_size))
                imgs.append(img)

            if self.modality == "events" or self.modality == "all":
                # load events frame
                events_frames = []
                for i in range(gap):
                    if self.use_synthesis:
                        frame_name = "{}/mmhpsd_events/{}/events_synthesis_frame_{:02d}/events_{:04d}.npz".format(
                            self.data_dir, action, self.channel, idx + i
                        )
                    else:
                        frame_name = "{}/mmhpsd_events/{}/events_frame_{:02d}/events_{:04d}.npz".format(
                            self.data_dir, action, self.channel, idx + i
                        )
                    events_frame_t = (
                        np.unpackbits(np.load(frame_name)["events_frame"])
                        .reshape(self.img_size, self.img_size, self.channel)
                        .astype(np.float32)
                    )
                    events_frames.append(events_frame_t)
                # [H, W, C * gap]
                events_frames = np.concatenate(events_frames, axis=-1)
                # [H, W, C * gap] -> [H, W, gap, C] -> [H, W, C]
                events_frames = np.sum(
                    events_frames.reshape(
                        self.img_size, self.img_size, gap, self.channel
                    ),
                    axis=2,
                )
                if self.use_synthesis:
                    events.append((events_frames > 0).astype(np.float32))
                else:
                    events.append((events_frames > 0).astype(np.float32))

        joints3d = np.stack(joints3d, axis=0)  # [T, 24, 3]
        joints2d = np.stack(joints2d, axis=0)  # [T, 24, 2]
        trans = np.stack(trans, axis=0)  # [T, 1, 3]
        theta = np.concatenate(theta, axis=0)  # [T, 72]
        beta = np.concatenate(beta, axis=0)  # [T, 10]
        if self.modality == "events" or self.modality == "all":
            events = np.stack(events, axis=0)  # [T, H, W, C]
        if self.modality == "img" or self.modality == "all":
            imgs = np.stack(imgs, axis=0)  # [T, H, W, C]

        # print(theta.shape, beta.shape, trans.shape, joints2d.shape, joints3d.shape, events.shape, imgs.shape)

        if self.aug:
            # transform events frame
            if self.modality == "events" or self.modality == "all":
                # events [T, H, W, C] -> [H, W, T, C]
                events_aug = np.transpose(events, [1, 2, 0, 3]).reshape(
                    [self.img_size, self.img_size, -1]
                )

                # transform events frame
                events_aug = generate_patch_image(
                    events_aug, do_flip, trans2d, (self.img_size, self.img_size)
                )
                events_aug = np.transpose(
                    events_aug.reshape(
                        [self.img_size, self.img_size, self.num_steps, self.channel]
                    ),
                    [2, 0, 1, 3],
                )

            if self.modality == "img" or self.modality == "all":
                # transform rgb
                imgs_aug = np.transpose(imgs, [1, 2, 0, 3]).reshape(
                    [self.img_size, self.img_size, -1]
                )
                imgs_aug = generate_patch_image(
                    imgs_aug, do_flip, trans2d, (self.img_size, self.img_size)
                )
                imgs_aug = np.transpose(
                    imgs_aug.reshape([self.img_size, self.img_size, self.num_steps, 3]),
                    [2, 0, 1, 3],
                )

            # transform 2d joints
            joints2d_aug = trans_point2d(joints2d, trans2d)

            # # transform 3d joints
            # trans_aug, aug_joints3d = [], []
            # for t in range(joints3d.shape[0]):
            #     joints3d_t = joints3d[t]
            #     # rotation_mat = rotate_2d_matrix(-np.pi * rot / 180)
            #     # joints3d[:, 0:2] = np.dot(rotation_mat, joints3d[:, 0:2].T).T
            #     joints3d_t[:, 0:2] = rotate_2d(joints3d_t[:, 0:2].T, -np.pi * rot / 180).T
            #     aug_trans_t = estimate_translation_np(
            #         joints3d_t, joints2d_aug[t], np.ones([joints3d_t.shape[0]]), self.cam_intr)
            #     aug_trans_t = np.expand_dims(aug_trans_t, axis=0)
            #     trans_aug.append(aug_trans_t)
            #     joints3d_t = joints3d_t + aug_trans_t
            #     aug_joints3d.append(joints3d_t)
            # trans_aug = np.stack(trans_aug, axis=0) + trans
            # joints3d_aug = np.stack(aug_joints3d, axis=0)

            # transform theta and get new joints3d and translation
            rotation_mat = np.eye(3)  # [3, 3]
            rotation_mat[0:2, 0:2] = rotate_2d_matrix(-np.pi * rot / 180)
            theta_aug = []
            for t in range(theta.shape[0]):
                theta_t = theta[t]
                r = cv2.Rodrigues(theta_t[0:3])[0]
                r_aug = np.dot(rotation_mat, r)
                theta_t[0:3] = cv2.Rodrigues(r_aug)[0][:, 0]
                theta_aug.append(theta_t)
            theta_aug = np.stack(theta_aug, axis=0)

            with torch.no_grad():
                _, joints3d, _ = self.smplmodel(
                    beta=torch.from_numpy(beta).float().to(self.device),
                    theta=torch.from_numpy(theta_aug).float().to(self.device),
                    get_skin=True,
                )
                joints3d = joints3d.detach().cpu().numpy()

            trans_aug = []
            for t in range(joints3d.shape[0]):
                joints3d_t = joints3d[t]
                aug_trans_t = estimate_translation_np(
                    joints3d_t,
                    joints2d_aug[t],
                    np.ones([joints3d_t.shape[0]]),
                    self.cam_intr,
                )
                aug_trans_t = np.expand_dims(aug_trans_t, axis=0)
                trans_aug.append(aug_trans_t)
            trans_aug = np.stack(trans_aug, axis=0)
            joints3d_aug = joints3d + trans_aug

            sample = {}
            sample["theta"] = torch.from_numpy(theta_aug).float()  # [T, 72]
            sample["beta"] = torch.from_numpy(beta).float()  # [T, 10]
            sample["trans"] = torch.from_numpy(trans_aug).float()  # [T, 1, 3]
            sample["joints2d"] = torch.from_numpy(joints2d_aug / self.img_size).float()
            sample["joints3d"] = torch.from_numpy(joints3d_aug).float()  # [T, 24, 3]
            sample["info"] = [dataset_name, action, frame_idx, gap]
            if self.modality == "events" or self.modality == "all":
                # NOTE: treat events {0, 1} as rgb
                events_aug = (events_aug * 255 - self.mean) / self.std
                sample["events"] = torch.from_numpy(
                    np.transpose(events_aug, [0, 3, 1, 2])
                ).float()  # [T, C, H, W]
            if self.modality == "img" or self.modality == "all":
                # normalize imgs
                imgs_aug = (imgs_aug - self.mean) / self.std
                sample["img"] = torch.from_numpy(
                    np.transpose(imgs_aug, [0, 3, 1, 2])
                ).float()  # [T, C, H, W]
            # print(theta_aug.shape, beta.shape, trans_aug.shape, joints2d_aug.shape,
            #       joints3d_aug.shape, events_aug.shape, imgs_aug.shape)
        else:
            sample = {}
            sample["theta"] = torch.from_numpy(theta).float()  # [T, 72]
            sample["beta"] = torch.from_numpy(beta).float()  # [T, 10]
            sample["trans"] = torch.from_numpy(trans).float()  # [T, 1, 3]
            sample["joints2d"] = torch.from_numpy(joints2d / self.img_size).float()
            sample["joints3d"] = torch.from_numpy(joints3d).float()  # [T, 24, 3]
            sample["info"] = [dataset_name, action, frame_idx, gap]
            if self.modality == "events" or self.modality == "all":
                # NOTE: treat events {0, 1} as rgb
                events = (events * 255 - self.mean) / self.std
                sample["events"] = torch.from_numpy(
                    np.transpose(events, [0, 3, 1, 2])
                ).float()  # [T, C, H, W]
            if self.modality == "img" or self.modality == "all":
                # normalize imgs
                imgs = (imgs - self.mean) / self.std
                sample["img"] = torch.from_numpy(
                    np.transpose(imgs, [0, 3, 1, 2])
                ).float()  # [T, C, H, W]

        return sample

    def obtain_all_clips(self):
        save_filename = "{}/mmhpsd_{}_{:02d}{:02d}.pkl".format(
            self.data_dir, self.mode, self.num_steps, self.max_gap
        )
        if os.path.exists(save_filename):
            print("load from {}".format(save_filename))
            all_clips = joblib.load(save_filename)
        else:
            all_clips = []
            tmp = sorted(os.listdir("{}/mmhpsd_events".format(self.data_dir)))
            action_names = []

            for action in tmp:
                subject = action.split("_")[0]
                if self.mode == "test":
                    if subject in ["subject01", "subject02", "subject07"]:
                        action_names.append(action)
                    # parameters to pick up clips from a video
                    gap = 2
                    skip = self.num_steps * gap
                else:
                    if subject not in ["subject01", "subject02", "subject07"]:
                        action_names.append(action)
                    gap = self.max_gap
                    skip = self.num_steps // 8

            count = 0
            for action in action_names:
                all_pose_files = list(
                    sorted(
                        os.listdir(
                            "{}/mmhpsd_events/{}/poses".format(self.data_dir, action)
                        )
                    )
                )
                n = len(all_pose_files)
                for idx in range(0, n - self.num_steps * gap - 1, skip):
                    pose_file = all_pose_files[idx]

                    frame_idx = int(pose_file.split("_")[1].split(".")[0])
                    end_frame_idx = frame_idx + self.num_steps * gap + 1
                    end_pose_idx = int(
                        all_pose_files[idx + self.num_steps * gap + 1]
                        .split("_")[1]
                        .split(".")[0]
                    )
                    if end_frame_idx == end_pose_idx:
                        # action, frame_idx
                        all_clips.append(("mmhpsd", action, frame_idx, count))
                        count += 1

            joblib.dump(all_clips, save_filename, compress=3)
            print("save as {}".format(save_filename))

        print("[mmphspd {}] {} samples".format(self.mode, len(all_clips)))
        return all_clips

    def visualize(self, idx, save_dir):
        assert self.modality == "all"
        sample = self.__getitem__(idx)
        dataset_name, action, frame_idx, gap = sample["info"]
        print(action, frame_idx, gap)

        # import smplx
        # device = torch.device("cpu")
        # smplmodel = smplx.create("../../smpl_model/models/", model_type="smpl",
        #                          gender="male", ext="pkl", batch_size=self.num_steps+1).to(device)
        # with torch.no_grad():
        #     outputp = smplmodel(betas=sample['beta'].to(device),
        #                         global_orient=sample['theta'][:, :3].to(device),
        #                         body_pose=sample['theta'][:, 3:].to(device),
        #                         transl=sample['trans'][:, 0, :].to(device),
        #                         return_verts=True)
        # verts = outputp.vertices.detach().cpu().numpy()  # [T+1, 6890, 3] w/ trans
        # joints3d = outputp.joints.detach().cpu().numpy()[:, 0:24, :]

        with torch.no_grad():
            verts, joints3d, _ = self.smplmodel(
                beta=sample["beta"].to(self.device),
                theta=sample["theta"].to(self.device),
                get_skin=True,
            )

        import sys

        sys.path.append("..")
        from utils.visualize_test_example import render_smpl_meshes

        trans = sample["trans"]
        verts = verts + trans
        faces = (
            torch.from_numpy(self.smplmodel.faces.astype(np.int64))
            .long()
            .unsqueeze(0)
            .repeat(verts.shape[0], 1, 1)
            .to(self.device)
        )
        render_imgs = render_smpl_meshes(verts, faces, self.cam_intr, self.img_size)
        # [T, H, W, C]
        render_imgs = (render_imgs[..., :3].cpu().numpy() * 255).astype(np.uint8)
        events = np.transpose(sample["events"].cpu().numpy(), [0, 2, 3, 1])
        imgs = np.transpose(sample["imgs"].cpu().numpy(), [0, 2, 3, 1])
        imgs = (imgs * self.std + self.mean).astype(np.uint8)  # [T, H, W, C]
        joints2d = sample["joints2d"].cpu().numpy() * self.img_size  # [T+1, 24, 2]
        joints3d = sample["joints3d"].cpu().numpy()  # [T+1, 24, 3]
        print(render_imgs.shape)

        frames = []
        for t in range(self.num_steps):
            img = imgs[t]
            render_img = render_imgs[t]

            # for i in range(self.channel):
            #     events_frame = np.zeros([self.img_size, self.img_size, 3], dtype=np.uint8) + 255
            #     events_frame[events[t, :, :, i] > 0, :] = np.array([87, 148, 191], dtype=np.uint8)
            #     frame = np.concatenate([img, events_frame, render_img], axis=1)
            #     frames.append(frame)

            img_joints2d = img.copy()
            for point in joints2d[t]:
                cv2.circle(
                    img_joints2d, (int(point[0]), int(point[1])), 1, (255, 0, 0), -1
                )

            img_joints3d = img.copy()
            proj_joints2d = projection_np(joints3d[t], self.cam_intr, True)
            for point in proj_joints2d:
                cv2.circle(
                    img_joints3d, (int(point[0]), int(point[1])), 1, (0, 0, 255), -1
                )

            events_frame = (
                np.zeros([self.img_size, self.img_size, 3], dtype=np.uint8) + 255
            )
            events_frame[np.sum(events[t], axis=-1) > 0, :] = np.array(
                [87, 148, 191], dtype=np.uint8
            )
            frame = np.concatenate(
                [img, events_frame, render_img, img_joints2d, img_joints3d], axis=1
            )
            frames.append(frame)

        import imageio

        demo_name = "{}/mmhpsd_{}_{:04d}.gif".format(save_dir, action, frame_idx)
        imageio.mimsave(demo_name, frames, "GIF", duration=gap * 1.0 / 15.0)
        print("save as {}".format(demo_name))


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    data_train = MMHPSDataset(
        data_dir="/data/shzou/SynEventHPD",
        smpl_dir="SMPL_MALE.pkl",
        mode="train",
        num_steps=8,
        max_gap=4,
        channel=3,  # default 3 to fit the pretrained backbone input channel
        img_size=256,
        modality="all",
        augmentation=True,
        use_synthesis=False,
    )
    data_train.visualize(4000, "../logs")
