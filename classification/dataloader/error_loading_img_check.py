from PIL import Image
import os


def load_img_folder(folders, data_dir, cpu_id):
    for folder in folders:
        all_fnames = os.listdir(os.path.join(data_dir, folder))
        for fname in all_fnames:
            if not fname.endswith(".JPEG"):
                print(f"Skipping non-JPEG file {fname}")
                continue

            path = os.path.join(data_dir, folder, fname)
            try:
                with open(path, "rb") as f:
                    img = Image.open(f)
                    img.convert("RGB")
            except:
                print(f"Error loading image {path}")
                # Error loading image /data/shzou/ImageNet/train/n02167151/n02167151_9510.JPEG
                # Error loading image /data/shzou/ImageNet/train/n03763968/n03763968_1845.JPEG
                continue
        print(f"CPU {cpu_id} finished processing folder {folder}")


def process_all(data_dir="/data/shzou/ImageNet/train", num_cpus=1):
    all_filenames = os.listdir(data_dir)

    N = len(all_filenames)
    n_files_cpu = N // num_cpus + 1
    print("Total number of files {}".format(N))

    import multiprocessing

    results = []
    pool = multiprocessing.Pool(num_cpus)
    for i in range(num_cpus):
        idx1 = i * n_files_cpu
        idx2 = min((i + 1) * n_files_cpu, N)
        results.append(
            pool.apply_async(
                load_img_folder, (all_filenames[idx1:idx2], data_dir, i + 1)
            )
        )
    pool.close()
    pool.join()
    pool.terminate()

    for result in results:
        tmp = result.get()
        if tmp is not None:
            print(tmp)
    print("Multi-cpu pre-processing ends.")


if __name__ == "__main__":
    process_all(data_dir="/data/shzou/ImageNet/train", num_cpus=32)
