import numpy as np
import os
import matplotlib.pyplot as plt


def generate_events_frame(events, num_partitions=4, h=256, w=256):
    # events [N, 3], v, u, in_pixel_time
    start_time = np.min(events[:, 2])
    end_time = np.max(events[:, 2])
    time_window = (end_time - start_time) / num_partitions
    events_frames = []
    for i in range(num_partitions):
        events_frame = np.zeros([h, w])
        idx = (events[:, 2] >= (start_time + i * time_window)) & (
            events[:, 2] < (start_time + (i + 1) * time_window)
        )
        v = events[idx, 1].astype(np.int32)
        u = events[idx, 0].astype(np.int32)
        for p in range(len(v)):
            events_frame[v[p], u[p]] += 1
        events_frames.append(events_frame)
    events_frames = np.stack(events_frames, axis=2)
    return events_frames


def process_all(
    data_dir="/data/shihao",
    num_partitions=4,
    img_size=256,
    num_splits=1,
    split_idx=0,
    subset="events",
):
    # ----------- collect actions ----------------
    action_names = []
    # filter out group4_time1
    for action in sorted(os.listdir("{}/mmhpsd_events".format(data_dir))):
        if "group4" not in action and "subject" in action:
            action_names.append(action)

    N = len(action_names)
    print("Total number of files {}".format(N))
    # logging.info('Total number of files {}'.format(N))
    n_files = N // num_splits + 1
    idx1 = split_idx * n_files
    idx2 = min((split_idx + 1) * n_files, N)

    print("-----------------------------------------")
    print(
        "prepare data for the following action_names:\n    "
        + "\n    ".join(action_names[idx1:idx2])
    )
    print("-----------------------------------------")

    # pose_filename = 'subject02_group1_time1'
    # action_names = [pose_filename]
    # idx1 = 0
    # idx2 = 1

    for file_idx, pose_filename in enumerate(action_names[idx1:idx2]):
        events_files = os.listdir(
            "{}/mmhpsd_events/{}/{}".format(data_dir, pose_filename, subset)
        )
        save_dir = "{}/mmhpsd_events/{}/{}_frame_{:02d}".format(
            data_dir, pose_filename, subset, num_partitions
        )
        os.makedirs(save_dir, exist_ok=True)

        # if len(events_files) == len(os.listdir(save_dir)):
        #     continue

        for idx, events_file in enumerate(events_files):
            frame_name = "{}/{}".format(save_dir, events_file)
            if os.path.exists(frame_name):
                continue

            try:
                data = np.load(
                    "{}/mmhpsd_events/{}/{}/{}".format(
                        data_dir, pose_filename, subset, events_file
                    )
                )
                events = np.concatenate([data["xy"], data["t"][:, np.newaxis]], axis=-1)
                events_frame = generate_events_frame(
                    events, num_partitions=num_partitions, h=img_size, w=img_size
                )
            except:
                fname = "{}/mmhpsd_events/{}/{}/{}".format(
                    data_dir, pose_filename, subset, events_file
                )
                print("Error loading file: {}".format(fname))
                raise ValueError

            if subset == "events":
                events_frame = (events_frame > 1).astype(np.uint8)
            else:
                # events_synethsis
                events_frame = (events_frame > 0).astype(np.uint8)

            # frame_name = '{}/{}'.format(save_dir, events_file.replace('.npz', '.png'))
            # cv2.imwrite(frame_name, events_frame.astype(np.uint8))

            np.savez_compressed(
                frame_name, events_frame=np.packbits(events_frame.ravel())
            )

            # if idx == 408:
            #     # tmp = cv2.imread(frame_name, -1)
            #     tmp = np.unpackbits(np.load(frame_name)['events_frame']).reshape(img_size, img_size, -1).astype(np.uint8)
            #     if num_partitions == 1:
            #         tmp = tmp[:, :, np.newaxis]
            #     plt.figure(figsize=(4*num_partitions, 8))
            #     for i in range(num_partitions):
            #         plt.subplot(1, num_partitions, i + 1)
            #         plt.imshow(tmp[:, :, i], cmap='gray')
            #         plt.title('# events: %i' % np.sum(tmp[:, :, i] > 0), fontdict={'fontsize': 12})
            #         # plt.axis('off')
            #     plt.show()

        print(
            "finish {} ({:05d} / {:05d})".format(
                pose_filename, file_idx + 1, idx2 - idx1
            )
        )


if __name__ == "__main__":
    process_all(
        data_dir="/data/shzou/SynEventHPD",
        num_partitions=3,
        subset="events",
        num_splits=4,
        split_idx=2,
    )
    # process_all(data_dir="/data/shzou/SynEventHPD", num_partitions=3, subset='events_synthesis')
