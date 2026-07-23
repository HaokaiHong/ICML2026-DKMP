import argparse


def eval_parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default="outputs/edm_1",
                        help='Specify model path')
    parser.add_argument('--output_path', type=str, default="outputs/edm_1",
                        help='Specify output path')
    parser.add_argument('--target_struct', type=str, default="1YKP",
                        help='Specify protein for DS')
    parser.add_argument('--save_traj', action='store_true', default=False,
                        help='save trajectory')
    args = parser.parse_args()
    return args


def parse_args():
    parser = argparse.ArgumentParser(description='AtomLevelDS')
    parser.add_argument('--exp_name', type=str, default='debug_10')
    parser.add_argument('--data_set', type=str, default='MISATO')
    #
    # parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--experiment_dir", type=str, default=None)
    # parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument('--model', type=str, default='egnn_dynamics',
                        help='our_dynamics | schnet | simple_dynamics | '
                             'kernel_dynamics | egnn_dynamics |gnn_dynamics')

    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--dp', type=eval, default=True,
                        help='True | False')
    parser.add_argument('--clip_grad', type=eval, default=True,
                        help='True | False')
    parser.add_argument('--dataset', type=str, default='qm9',
                        help='qm9 | qm9_second_half (train only on the last 50K samples of the training dataset) | qm9_few_shot')
    parser.add_argument('--wandb_usr', type=str)
    parser.add_argument('--no_wandb', action='store_true', help='Disable wandb')
    parser.add_argument('--online', type=bool, default=True, help='True = wandb online -- False = wandb offline')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='enables CUDA training')
    parser.add_argument('--save_model', type=eval, default=True,
                        help='save model')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of worker for the dataloader')
    parser.add_argument('--test_epochs', type=int, default=10)
    parser.add_argument('--data_augmentation', type=eval, default=False, help='use attention in the EGNN')
    parser.add_argument('--resume', type=str, default=None,
                        help='')
    parser.add_argument('--start_epoch', type=int, default=0,
                        help='')
    parser.add_argument('--debug', action='store_true', default=False,
                        help='debug')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='Amount of EMA decay, 0 means off. A reasonable value'
                             ' is 0.999.')
    #
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument("--dilation", type=int, default=5)

    # Parameters for AdK
    parser.add_argument('--delta_frame', type=int, default=50,
                        help='Number of frames delta.')
    parser.add_argument("--backbone", action="store_true",
                        help="Load backbone data of protein")
    parser.add_argument("--load_cached", action="store_true", help="Load cached dataset.")
    parser.add_argument('--data_dir', type=str, default='data/mdanalysis/dataset/',
                        help='Data directory.')
    args = parser.parse_args()
    return args
