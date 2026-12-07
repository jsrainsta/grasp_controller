"""Shared box/bottle execution mode; observation and fine approach are separate."""


def add_pregrasp_options(parser, default=True):
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--multi-segment-pregrasp',dest='single_segment_pregrasp',action='store_false',
                      help='使用原来的多段预接近；默认单段平滑预接近')
    mode.add_argument('--single-segment-pregrasp',dest='single_segment_pregrasp',action='store_true',
                      help='单段平滑预接近（默认，兼容原命令）')
    parser.set_defaults(single_segment_pregrasp=default)


def pregrasp_mode_argument(config):
    return '--single-segment-pregrasp' if config.get('single_segment_pregrasp',True) else '--multi-segment-pregrasp'
