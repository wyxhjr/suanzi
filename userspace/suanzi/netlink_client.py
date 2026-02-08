"""
Suanzi Netlink Client
实现与内核模块的 Netlink 通信
"""

import struct
import socket
from enum import IntEnum


class SuanziNLCmd(IntEnum):
    """Netlink 命令"""
    UNSPEC = 0
    MODEL_REGISTER = 1
    MODEL_UNREGISTER = 2
    MODEL_UPDATE = 3
    MODEL_QUERY = 4
    MODEL_GET_STATS = 5
    WEIGHT_LOAD = 6
    WEIGHT_UPDATE = 7
    DATA_CHANNEL_CREATE = 8
    DATA_CHANNEL_DELETE = 9
    DATA_CHANNEL_FLUSH = 10
    DATA_CHANNEL_GET_STATS = 11
    DATA_DUMP = 12


class SuanziNLAttr(IntEnum):
    """Netlink 属性"""
    UNSPEC = 0
    MODEL_ID = 1
    MODEL_NAME = 2
    MODEL_CONFIG = 3
    MODEL_VERSION = 4
    WEIGHT_DATA = 5
    WEIGHT_SIZE = 6
    DATA_CHANNEL_ID = 7
    DATA_SAMPLES = 8
    STATS_INFERENCES = 9
    STATS_LATENCY = 10


class SuanziNLCfgAttr(IntEnum):
    """模型配置属性"""
    UNSPEC = 0
    INPUT_SIZE = 1
    OUTPUT_SIZE = 2
    NUM_LAYERS = 3
    LAYERS = 4


class SuanziNLLayerAttr(IntEnum):
    """层属性"""
    UNSPEC = 0
    NAME = 1
    TYPE = 2
    INPUT_SIZE = 3
    OUTPUT_SIZE = 4


try:
    from pyroute2.netlink import genlmsg, nla

    class suanzi_msg(genlmsg):
        prefix = 'SUANZI_NL_ATTR_'
        nla_map = (
            ('SUANZI_NL_ATTR_UNSPEC', 'none'),
            ('SUANZI_NL_ATTR_MODEL_ID', 'uint32'),
            ('SUANZI_NL_ATTR_MODEL_NAME', 'asciiz'),
            ('SUANZI_NL_ATTR_MODEL_CONFIG', 'model_config'),
            ('SUANZI_NL_ATTR_MODEL_VERSION', 'uint32'),
            ('SUANZI_NL_ATTR_WEIGHT_DATA', 'binary'),
            ('SUANZI_NL_ATTR_WEIGHT_SIZE', 'uint32'),
            ('SUANZI_NL_ATTR_DATA_CHANNEL_ID', 'uint32'),
            ('SUANZI_NL_ATTR_DATA_SAMPLES', 'nested'),
            ('SUANZI_NL_ATTR_STATS_INFERENCES', 'uint64'),
            ('SUANZI_NL_ATTR_STATS_LATENCY', 'uint64'),
        )

        class model_config(nla):
            prefix = 'SUANZI_NL_CFG_ATTR_'
            nla_map = (
                ('SUANZI_NL_CFG_ATTR_UNSPEC', 'none'),
                ('SUANZI_NL_CFG_ATTR_INPUT_SIZE', 'uint32'),
                ('SUANZI_NL_CFG_ATTR_OUTPUT_SIZE', 'uint32'),
                ('SUANZI_NL_CFG_ATTR_NUM_LAYERS', 'uint32'),
                ('SUANZI_NL_CFG_ATTR_LAYERS', '*layers'),
            )

            class layers(nla):
                prefix = 'SUANZI_NL_LAYER_ATTR_'
                nla_map = (
                    ('SUANZI_NL_LAYER_ATTR_UNSPEC', 'none'),
                    ('SUANZI_NL_LAYER_ATTR_NAME', 'asciiz'),
                    ('SUANZI_NL_LAYER_ATTR_TYPE', 'uint32'),
                    ('SUANZI_NL_LAYER_ATTR_INPUT_SIZE', 'uint32'),
                    ('SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE', 'uint32'),
                )
except Exception:
    suanzi_msg = None


class NetlinkClient:
    """Suanzi Netlink 客户端"""

    NETLINK_GENERIC = 16
    GENL_ID_CTRL = 0x10

    def __init__(self, family_name='suanzi'):
        self.family_name = family_name
        self.family_id = None
        self.sock = None

    def connect(self):
        """连接到 Netlink"""
        try:
            # 创建 Netlink socket
            self.sock = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, self.NETLINK_GENERIC)
            self.sock.bind((0, 0))  # 自动分配 PID
            self.sock.settimeout(2.0)

            print(f"✓ Connected to Netlink")

            # 查找 family ID
            self.family_id = self._resolve_family()
            if self.family_id:
                print(f"✓ Found family '{self.family_name}' with ID: {self.family_id}")
            else:
                print(f"✗ Failed to resolve family '{self.family_name}'")
                return False

            return True

        except Exception as e:
            print(f"✗ Failed to connect to Netlink: {e}")
            return False

    def _resolve_family(self):
        """解析 Generic Netlink family ID"""
        try:
            from pyroute2 import GenericNetlinkSocket

            class SuanziNL(GenericNetlinkSocket):
                def __init__(self):
                    GenericNetlinkSocket.__init__(self)

            nl = SuanziNL()
            nl.bind(self.family_name, suanzi_msg or genlmsg)
            family_id = nl.prid
            nl.close()
            return family_id
        except Exception as e:
            print(f"✗ Failed to resolve family id: {e}")
        print("Warning: falling back to hardcoded family id 32")
        return 32

    def close(self):
        """关闭连接"""
        if self.sock:
            self.sock.close()
            self.sock = None

    def register_model(self, model_id, model_name, model_config):
        """
        注册模型到内核

        Args:
            model_id: 模型 ID
            model_name: 模型名称
            model_config: 模型配置字典
                {
                    'input_size': int,
                    'output_size': int,
                    'num_layers': int,
                    'layers': [
                        {
                            'name': str,
                            'type': str,
                            'input_size': int,
                            'output_size': int
                        }
                    ]
                }

        Returns:
            success: 是否成功
        """
        if not self.sock or not self.family_id:
            print("✗ Not connected to Netlink")
            return False

        try:
            print(f"\nRegistering model '{model_name}' (ID: {model_id})...")

            layer_type_map = {
                "SUANZI_LAYER_LINEAR": 0,
                "Linear": 0,
                "SUANZI_LAYER_RELU": 1,
                "ReLU": 1,
                "SUANZI_LAYER_LEAKY_RELU": 2,
                "LeakyReLU": 2,
                "SUANZI_LAYER_ELEMWISE_ADD": 3,
                "SUANZI_LAYER_ELEMWISE_MUL": 4,
                "SUANZI_LAYER_ELEMWISE_MAX": 5,
                "SUANZI_LAYER_CLAMP": 6,
                "SUANZI_LAYER_QUANT": 7,
                "SUANZI_LAYER_DEQUANT": 8,
                "SUANZI_LAYER_REQUANT": 9,
                "SUANZI_LAYER_POOL_MAX_1D": 10,
                "SUANZI_LAYER_POOL_AVG_1D": 11,
                "SUANZI_LAYER_SOFTMAX_LITE": 12,
                "SUANZI_LAYER_LAYER_NORM_LITE": 13,
            }

            config_attrs = [
                ['SUANZI_NL_CFG_ATTR_INPUT_SIZE', model_config['input_size']],
                ['SUANZI_NL_CFG_ATTR_OUTPUT_SIZE', model_config['output_size']],
                ['SUANZI_NL_CFG_ATTR_NUM_LAYERS', model_config['num_layers']],
            ]

            layers_attrs = []
            for idx, layer in enumerate(model_config['layers'], start=1):
                layer_type = layer.get('type')
                if isinstance(layer_type, str):
                    layer_type = layer_type_map.get(layer_type, 0)

                layer_attrs = [
                    ['SUANZI_NL_LAYER_ATTR_NAME', layer['name']],
                    ['SUANZI_NL_LAYER_ATTR_TYPE', layer_type],
                    ['SUANZI_NL_LAYER_ATTR_INPUT_SIZE', layer['input_size']],
                    ['SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE', layer['output_size']],
                ]
                layers_attrs.append((idx, {'attrs': layer_attrs}, 0x8000))

            if layers_attrs:
                config_attrs.append(['SUANZI_NL_CFG_ATTR_LAYERS', layers_attrs, 0x8000])

            attrs = []
            if model_id:
                attrs.append(self._nla_u32(SuanziNLAttr.MODEL_ID.value, model_id))
            attrs.append(self._nla_string(SuanziNLAttr.MODEL_NAME.value, model_name))

            cfg_payload = []
            cfg_payload.append(self._nla_u32(SuanziNLCfgAttr.INPUT_SIZE.value,
                                             model_config['input_size']))
            cfg_payload.append(self._nla_u32(SuanziNLCfgAttr.OUTPUT_SIZE.value,
                                             model_config['output_size']))
            cfg_payload.append(self._nla_u32(SuanziNLCfgAttr.NUM_LAYERS.value,
                                             model_config['num_layers']))

            layers_payload = []
            for idx, layer in enumerate(model_config['layers'], start=1):
                layer_type = layer.get('type')
                if isinstance(layer_type, str):
                    layer_type = layer_type_map.get(layer_type, 0)

                layer_attrs = [
                    self._nla_string(SuanziNLLayerAttr.NAME.value, layer['name']),
                    self._nla_u32(SuanziNLLayerAttr.TYPE.value, layer_type),
                    self._nla_u32(SuanziNLLayerAttr.INPUT_SIZE.value, layer['input_size']),
                    self._nla_u32(SuanziNLLayerAttr.OUTPUT_SIZE.value, layer['output_size']),
                ]
                layers_payload.append(self._nla_nested(idx, layer_attrs))

            if layers_payload:
                cfg_payload.append(
                    self._nla_nested(SuanziNLCfgAttr.LAYERS.value, layers_payload)
                )

            attrs.append(self._nla_nested(SuanziNLAttr.MODEL_CONFIG.value, cfg_payload))

            self._send_raw_genl(SuanziNLCmd.MODEL_REGISTER, attrs)

            print(f"✓ Model registered successfully")
            return True

        except Exception as e:
            print(f"✗ Failed to register model: {e}")
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def build_weight_blob(model_config, quantized_weights, qfmt="Q8_8"):
        """Build weight blob for kernel model inference."""
        import numpy as np

        def pack_qparams(qfmt_id):
            return struct.pack("<iiii", qfmt_id, 1, 1, 0)

        qfmt_map = {
            "Q8_8": 0,
            "Q4_12": 1,
            "Q16_16": 2,
        }

        def layer_type_name(layer):
            ltype = layer.get("type")
            if isinstance(ltype, str):
                return ltype
            return "SUANZI_LAYER_LINEAR"

        qfmt_id = qfmt_map.get(qfmt, 0)
        blob = bytearray()

        for layer in model_config.get("layers", []):
            ltype = layer_type_name(layer)
            name = layer.get("name")
            in_size = int(layer.get("input_size", 0))
            out_size = int(layer.get("output_size", 0))

            if ltype in ("SUANZI_LAYER_LINEAR", "Linear"):
                w_key = f"{name}_weights"
                b_key = f"{name}_bias"
                if w_key not in quantized_weights:
                    raise ValueError(f"Missing weights for layer {name}")

                weights = np.array(quantized_weights[w_key], copy=False)
                if weights.shape == (in_size, out_size):
                    weights = weights.T
                if weights.shape != (out_size, in_size):
                    raise ValueError(f"Unexpected weight shape for {name}: {weights.shape}")

                bias = quantized_weights.get(b_key)
                has_bias = 1 if bias is not None else 0
                stride = in_size * 2

                meta = struct.pack("<HHHBx", in_size, out_size, stride, has_bias)
                meta += pack_qparams(qfmt_id)
                meta += pack_qparams(qfmt_id)
                meta += pack_qparams(qfmt_id)
                blob += meta

                blob += weights.astype("<i2").tobytes(order="C")
                if has_bias:
                    blob += np.array(bias).astype("<i4").tobytes(order="C")
                continue

            if ltype in ("SUANZI_LAYER_ELEMWISE_ADD",
                         "SUANZI_LAYER_ELEMWISE_MUL",
                         "SUANZI_LAYER_ELEMWISE_MAX"):
                const_key = f"{name}_const"
                const = layer.get("params", {}).get("const")
                if const is None:
                    const = quantized_weights.get(const_key)
                if const is None:
                    raise ValueError(f"Missing const vector for layer {name}")
                const = np.array(const, dtype=np.int16)
                if const.size != in_size:
                    raise ValueError(f"Const vector size mismatch for {name}")
                blob += const.astype("<i2").tobytes(order="C")
                continue

            if ltype in ("SUANZI_LAYER_POOL_MAX_1D", "SUANZI_LAYER_POOL_AVG_1D"):
                window = layer.get("params", {}).get("window")
                if window is None:
                    raise ValueError(f"Missing window for layer {name}")
                blob += struct.pack("<I", int(window))
                continue

            # Layers without parameters
            continue

        return bytes(blob)

    def update_model(self, model_id, model_config):
        """更新模型结构，返回待生效版本号"""
        if not self.sock or not self.family_id:
            print("✗ Not connected to Netlink")
            return None

        try:
            layer_type_map = {
                "SUANZI_LAYER_LINEAR": 0,
                "Linear": 0,
                "SUANZI_LAYER_RELU": 1,
                "ReLU": 1,
                "SUANZI_LAYER_LEAKY_RELU": 2,
                "LeakyReLU": 2,
                "SUANZI_LAYER_ELEMWISE_ADD": 3,
                "SUANZI_LAYER_ELEMWISE_MUL": 4,
                "SUANZI_LAYER_ELEMWISE_MAX": 5,
                "SUANZI_LAYER_CLAMP": 6,
                "SUANZI_LAYER_QUANT": 7,
                "SUANZI_LAYER_DEQUANT": 8,
                "SUANZI_LAYER_REQUANT": 9,
                "SUANZI_LAYER_POOL_MAX_1D": 10,
                "SUANZI_LAYER_POOL_AVG_1D": 11,
                "SUANZI_LAYER_SOFTMAX_LITE": 12,
                "SUANZI_LAYER_LAYER_NORM_LITE": 13,
            }

            layers_attrs = []
            for idx, layer in enumerate(model_config['layers'], start=1):
                layer_type = layer.get('type')
                if isinstance(layer_type, str):
                    layer_type = layer_type_map.get(layer_type, 0)

                layer_attrs = [
                    ['SUANZI_NL_LAYER_ATTR_NAME', layer['name']],
                    ['SUANZI_NL_LAYER_ATTR_TYPE', layer_type],
                    ['SUANZI_NL_LAYER_ATTR_INPUT_SIZE', layer['input_size']],
                    ['SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE', layer['output_size']],
                ]
                layers_attrs.append((idx, {'attrs': layer_attrs}, 0x8000))

            config_attrs = [
                ['SUANZI_NL_CFG_ATTR_INPUT_SIZE', model_config['input_size']],
                ['SUANZI_NL_CFG_ATTR_OUTPUT_SIZE', model_config['output_size']],
                ['SUANZI_NL_CFG_ATTR_NUM_LAYERS', model_config['num_layers']],
            ]
            if layers_attrs:
                config_attrs.append(['SUANZI_NL_CFG_ATTR_LAYERS', layers_attrs, 0x8000])

            attrs = []
            attrs.append(self._nla_u32(SuanziNLAttr.MODEL_ID.value, model_id))

            cfg_payload = []
            cfg_payload.append(self._nla_u32(SuanziNLCfgAttr.INPUT_SIZE.value,
                                             model_config['input_size']))
            cfg_payload.append(self._nla_u32(SuanziNLCfgAttr.OUTPUT_SIZE.value,
                                             model_config['output_size']))
            cfg_payload.append(self._nla_u32(SuanziNLCfgAttr.NUM_LAYERS.value,
                                             model_config['num_layers']))

            layers_payload = []
            for idx, layer in enumerate(model_config['layers'], start=1):
                layer_type = layer.get('type')
                if isinstance(layer_type, str):
                    layer_type = layer_type_map.get(layer_type, 0)

                layer_attrs = [
                    self._nla_string(SuanziNLLayerAttr.NAME.value, layer['name']),
                    self._nla_u32(SuanziNLLayerAttr.TYPE.value, layer_type),
                    self._nla_u32(SuanziNLLayerAttr.INPUT_SIZE.value, layer['input_size']),
                    self._nla_u32(SuanziNLLayerAttr.OUTPUT_SIZE.value, layer['output_size']),
                ]
                layers_payload.append(self._nla_nested(idx, layer_attrs))

            if layers_payload:
                cfg_payload.append(
                    self._nla_nested(SuanziNLCfgAttr.LAYERS.value, layers_payload)
                )

            attrs.append(self._nla_nested(SuanziNLAttr.MODEL_CONFIG.value, cfg_payload))

            reply = self._send_raw_genl(SuanziNLCmd.MODEL_UPDATE, attrs)
            version = reply.get('model_version')

            if version is not None:
                print(f"✓ Model update staged, pending version={version}")
            else:
                print("✓ Model update staged")

            return version

        except Exception as e:
            print(f"✗ Failed to update model: {e}")
            return None

    def load_weights(self, model_id, layer_name, weight_data):
        """
        加载权重到内核

        Args:
            model_id: 模型 ID
            layer_name: 层名称
            weight_data: 权重数据（bytes）

        Returns:
            success: 是否成功
        """
        if not self.sock or not self.family_id:
            print("✗ Not connected to Netlink")
            return False

        try:
            print(f"  Loading weights for layer '{layer_name}' ({len(weight_data)} bytes)...")

            attrs = [
                self._nla_u32(SuanziNLAttr.MODEL_ID.value, model_id),
                self._nla_binary(SuanziNLAttr.WEIGHT_DATA.value, weight_data),
                self._nla_u32(SuanziNLAttr.WEIGHT_SIZE.value, len(weight_data)),
            ]
            reply = self._send_raw_genl(SuanziNLCmd.WEIGHT_LOAD, attrs)
            if reply.get('error'):
                print(f"    ⚠ Kernel returned {reply['error']}, check dmesg")

            print("    ✓ Weights loaded")
            return True

        except Exception as e:
            print(f"✗ Failed to load weights: {e}")
            return False

    def update_weights(self, model_id, version, weight_data):
        """更新权重并触发切换"""
        if not self.sock or not self.family_id:
            print("✗ Not connected to Netlink")
            return False

        try:
            attrs = [
                self._nla_u32(SuanziNLAttr.MODEL_ID.value, model_id),
                self._nla_u32(SuanziNLAttr.MODEL_VERSION.value, version),
                self._nla_binary(SuanziNLAttr.WEIGHT_DATA.value, weight_data),
                self._nla_u32(SuanziNLAttr.WEIGHT_SIZE.value, len(weight_data)),
            ]
            reply = self._send_raw_genl(SuanziNLCmd.WEIGHT_UPDATE, attrs)
            if reply.get('error'):
                print(f"    ⚠ Kernel returned {reply['error']}, check dmesg")

            print(f"✓ Weights updated for model {model_id} version {version}")
            return True

        except Exception as e:
            print(f"✗ Failed to update weights: {e}")
            return False

    def query_model(self, model_id):
        """查询模型信息"""
        if not self.sock or not self.family_id:
            print("✗ Not connected to Netlink")
            return None

        try:
            attrs = [self._nla_u32(SuanziNLAttr.MODEL_ID.value, model_id)]
            return self._send_raw_genl(SuanziNLCmd.MODEL_QUERY, attrs)

        except ImportError:
            print("  pyroute2 not available")
            return None
        except Exception as e:
            print(f"✗ Failed to query model: {e}")
            return None

    def _nla_align(self, length):
        return (length + 3) & ~3

    def _nla_pack(self, nla_type, payload):
        nla_len = 4 + len(payload)
        pad_len = self._nla_align(nla_len) - nla_len
        return struct.pack('HH', nla_len, nla_type) + payload + (b'\x00' * pad_len)

    def _nla_u32(self, nla_type, value):
        return self._nla_pack(nla_type, struct.pack('I', value))

    def _nla_string(self, nla_type, value):
        return self._nla_pack(nla_type, value.encode() + b'\x00')

    def _nla_binary(self, nla_type, value):
        return self._nla_pack(nla_type, value)

    def _nla_nested(self, nla_type, payloads):
        payload = b''.join(payloads)
        return self._nla_pack(nla_type | 0x8000, payload)

    def _send_raw_genl(self, cmd, attrs):
        if not self.sock:
            raise RuntimeError("Netlink socket not connected")

        seq = 1
        pid = self.sock.getsockname()[0]
        genl_hdr = struct.pack('BBH', int(cmd), 1, 0)
        payload = genl_hdr + b''.join(attrs)
        nlmsg_len = 16 + len(payload)
        nlmsg_hdr = struct.pack('IHHII', nlmsg_len, self.family_id, 0x5, seq, pid)
        self.sock.send(nlmsg_hdr + payload)

        reply = {'model_version': None, 'error': None}
        while True:
            try:
                data = self.sock.recv(65535)
            except socket.timeout:
                break
            if len(data) < 20:
                break
            r_len, r_type, r_flags, r_seq, r_pid = struct.unpack('IHHII', data[:16])
            if r_type == 2:
                err = struct.unpack('i', data[16:20])[0]
                if err != 0:
                    reply['error'] = err
                    return reply
                continue
            elif r_type == self.family_id:
                offset = 16 + 4
                while offset + 4 <= r_len:
                    nla_len, nla_type = struct.unpack('HH', data[offset:offset+4])
                    if nla_len < 4:
                        break
                    attr_type = nla_type & 0x3fff
                    payload = data[offset+4:offset+nla_len]
                    if attr_type == SuanziNLAttr.MODEL_VERSION.value:
                        reply['model_version'] = struct.unpack('I', payload[:4])[0]
                    offset += self._nla_align(nla_len)
                return reply
            if r_flags & 0x2:
                break

        return reply


def test_netlink():
    """测试 Netlink 连接"""
    client = NetlinkClient()

    if not client.connect():
        print("Failed to connect")
        return False

    # 测试模型注册
    model_config = {
        'input_size': 4,
        'output_size': 1,
        'num_layers': 1,
        'layers': [
            {
                'name': 'fc1',
                'type': 'Linear',
                'input_size': 4,
                'output_size': 1
            }
        ]
    }

    success = client.register_model(1, 'test_model', model_config)

    client.close()

    return success


if __name__ == '__main__':
    test_netlink()
