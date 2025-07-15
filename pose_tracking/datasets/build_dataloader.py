import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .mmhpsd import MMHPSDataset
from utils import misc


def build_dataloader(config):
    dataset_train = HumanPoseDataset(
        data_dir=config.data_dir,
        smpl_dir=config.smpl_dir,
        mode="train",
        num_steps=config.num_frames,
        max_gap=config.max_gap,
        channel=config.channel,
        img_size=config.img_size,
        modality=config.modality,
        augmentation=config.use_augmentation,
        use_mmhpsd=config.use_mmhpsd,
    )
    dataset_test = HumanPoseDataset(
        data_dir=config.data_dir,
        smpl_dir=config.smpl_dir,
        mode="test",
        num_steps=config.num_frames,
        max_gap=config.max_gap,
        channel=config.channel,
        img_size=config.img_size,
        modality=config.modality,
        augmentation=False,
        use_mmhpsd=config.use_mmhpsd,
    )
    print("[smpl_dir] {}".format(config.smpl_dir))

    # setup sampler for multi-gpu training
    if config.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        # print(f"Sampler_train = {str(sampler_train)}")
        sampler_test = torch.utils.data.DistributedSampler(
            dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )  # shuffle=True to reduce monitor bias
        # print(f"Sampler_test = {str(sampler_test)}")
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    dataloader_train = DataLoader(
        dataset_train,
        batch_size=config.batch_size,
        num_workers=config.num_worker,
        pin_memory=config.pin_memory,
        sampler=sampler_train,
    )
    dataloader_test = DataLoader(
        dataset_test,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_worker,
        pin_memory=config.pin_memory,
        sampler=sampler_test,
    )

    return dataloader_train, dataloader_test


class HumanPoseDataset(Dataset):
    def __init__(
        self,
        data_dir="/data/shzou/SynEventHPD",
        smpl_dir="SMPL_MALE.pkl",
        mode="train",
        num_steps=64,
        max_gap=4,
        channel=4,  # corresponds to frame
        img_size=256,
        modality="events",
        augmentation=False,
        use_mmhpsd=True,
        use_mmhpsd_synthesis=False,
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
        self.aug = augmentation
        self.smpl_dir = smpl_dir

        self.use_mmhpsd = use_mmhpsd
        self.mmhpsd_dataloader = None
        self.use_mmhpsd_synthesis = use_mmhpsd_synthesis

        self.all_clips = self.obtain_all_clips()

    def __len__(self):
        return len(self.all_clips)

    def __getitem__(self, idx):
        dataset_name, action, frame_idx, set_idx = self.all_clips[idx]
        if dataset_name == "mmhpsd":
            return self.mmhpsd_dataloader[set_idx]
        else:
            raise ValueError("Dataset name {} unkonw.".format(dataset_name))

    def obtain_all_clips(self):
        all_clips = []
        if self.use_mmhpsd:
            self.mmhpsd_dataloader = MMHPSDataset(
                data_dir=self.data_dir,
                smpl_dir=self.smpl_dir,
                mode=self.mode,
                num_steps=self.num_steps,
                max_gap=self.max_gap,
                channel=self.channel,  # corresponds to frame
                img_size=self.img_size,
                modality=self.modality,
                augmentation=self.aug,
                use_synthesis=self.use_mmhpsd_synthesis,
            )
            all_clips += self.mmhpsd_dataloader.all_clips
        else:
            raise NotImplementedError("Only MMHPSD implemented.")
        print("[in total {}] {} samples".format(self.mode, len(all_clips)))
        return all_clips


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    data_train = HumanPoseDataset(
        data_dir="/data/shihao",
        smpl_dir="../smpl_model/basicModel_m_lbs_10_207_0_v1.0.0.pkl",
        mode="train",
        num_steps=64,
        max_gap=4,
        channel=4,  # corresponds to frame
        img_size=256,
        modality="all",
        augmentation=True,
        use_mmhpsd=True,
    )
    for i in range(len(data_train)):
        if i % 1000 == 0:
            print(i, len(data_train))

        sample = data_train[i]
        for k, v in sample.items():
            if k == "info":
                continue
            if torch.isnan(v).any():
                print(sample["info"])

    # data_train.mmhpsd_dataloader.visualize(8000, '/home/shihao/demo_events')

    # data_test = EventDataloader(
    #     data_dir='/data/shihao',
    #     smpl_dir='../smpl_model/basicModel_m_lbs_10_207_0_v1.0.0.pkl',
    #     mode='test',
    #     num_steps=64,
    #     max_gap=4,
    #     channel=4,  # corresponds to frame
    #     img_size=256,
    #     modality='all',
    #     augmentation=False,
    #     use_mmhpsd=True,
    #     use_h36m=False,
    #     use_amass=False,
    #     use_phspd=False,
    # )
