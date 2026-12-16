// Provenance: written in this repository for packet SV-7b (ONE_MIND.md §8.4.9), 2026-12-16. The vectors are NIST's
// (CAVS 14.0, gcmEncryptExtIV256.rsp, generated 2012-08-31): every one in the file with a 96-bit IV, no plaintext
// and a 128-bit tag, read from the copy in pyca/cryptography.
#include "rt_content_tag.h"
#include "rt_internal.h"
#include "tests/rt_test.h"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

namespace {

struct Vector {
    const char *key, *iv, *aad, *tag;
};
const Vector kVectors[] = {
    {"b52c505a37d78eda5dd34f20c22540ea1b58963cf8e5bf8ffa85f9f2492505b4", "516c33929df5a3284ff463d7",
     "",
     "bdc1ac884d332457a1d2664f168c76f0"},
    {"5fe0861cdc2690ce69b3658c7f26f8458eec1c9243c5ba0845305d897e96ca0f", "770ac1a5a3d476d5d96944a1",
     "",
     "196d691e1047093ca4b3d2ef4baba216"},
    {"7620b79b17b21b06d97019aa70e1ca105e1c03d2a0cf8b20b5a0ce5c3903e548", "60f56eb7a4b38d4f03395511",
     "",
     "f570c38202d94564bab39f75617bc87a"},
    {"7e2db00321189476d144c5f27e787087302a48b5f7786cd91e93641628c2328b", "ea9d525bf01de7b2234b606a",
     "",
     "db9df5f14f6c9f2ae81fd421412ddbbb"},
    {"a23dfb84b5976b46b1830d93bcf61941cae5e409e4f5551dc684bdcef9876480", "5aa345908048de10a2bd3d32",
     "",
     "f28217649230bd7a40a9a4ddabc67c43"},
    {"dfe928f86430b78add7bb7696023e6153d76977e56103b180253490affb9431c", "1dd0785af9f58979a10bd62d",
     "",
     "a55eb09e9edef58d9f671d72207f8b3c"},
    {"34048db81591ee68224956bd6989e1630fcf068d7ff726ae81e5b29f548cfcfb", "1621d34cff2a5b250c7b76fc",
     "",
     "4992ec3d57cccfa58fd8916c59b70b11"},
    {"a1114f8749c72b8cef62e7503f1ad921d33eeede32b0b5b8e0d6807aa233d0ad", "a190ed3ff2e238be56f90bd6",
     "",
     "c8464d95d540fb191156fbbc1608842a"},
    {"ddbb99dc3102d31102c0e14b238518605766c5b23d9bea52c7c5a771042c85a0", "95d15ed75c6a109aac1b1d86",
     "",
     "813d1da3775cacd78e96d86f036cff96"},
    {"1faa506b8f13a2e6660af78d92915adf333658f748f4e48fa20135a29e9abe5f", "e50f278d3662c99d750f60d3",
     "",
     "aec7ece66b7344afd6f6cc7419cf6027"},
    {"f30b5942faf57d4c13e7a82495aedf1b4e603539b2e1599317cc6e53225a2493", "336c388e18e6abf92bb739a9",
     "",
     "ddaf8ef4cb2f8a6d401f3be5ff0baf6a"},
    {"daf4d9c12c5d29fc3fa936532c96196e56ae842e47063a4b29bfff2a35ed9280", "5381f21197e093b96cdac4fa",
     "",
     "7f1832c7f7cd7812a004b79c3d399473"},
    {"6b524754149c81401d29a4b8a6f4a47833372806b2d4083ff17f2db3bfc17bca", "ac7d3d618ab690555ec24408",
     "",
     "db07a885e2bd39da74116d06c316a5c9"},
    {"cff083303ff40a1f66c4aed1ac7f50628fe7e9311f5d037ebf49f4a4b9f0223f", "45d46e1baadcfbc8f0e922ff",
     "",
     "1687c6d459ea481bf88e4b2263227906"},
    {"3954f60cddbb39d2d8b058adf545d5b82490c8ae9283afa5278689041d415a3a", "8fb3d98ef24fba03746ac84f",
     "",
     "7fb130855dfe7a373313361f33f55237"},
    {"78dc4e0aaf52d935c3c01eea57428f00ca1fd475f5da86a49c8dd73d68c8e223", "d79cf22d504cc793c3fb6c8a",
     "b96baa8c1c75a671bfb2d08d06be5f36",
     "3e5d486aa2e30b22e040b85723a06e76"},
    {"4457ff33683cca6ca493878bdc00373893a9763412eef8cddb54f91318e0da88", "699d1f29d7b8c55300bb1fd2",
     "6749daeea367d0e9809e2dc2f309e6e3",
     "d60c74d2517fde4a74e0cd4709ed43a9"},
    {"4d01c96ef9d98d4fb4e9b61be5efa772c9788545b3eac39eb1cacb997a5f0792", "32124a4d9e576aea2589f238",
     "d72bad0c38495eda50d55811945ee205",
     "6d6397c9e2030f5b8053bfe510f3f2cf"},
    {"8378193a4ce64180814bd60591d1054a04dbc4da02afde453799cd6888ee0c6c", "bd8b4e352c7f69878a475435",
     "1c6b343c4d045cbba562bae3e5ff1b18",
     "0833967a6a53ba24e75c0372a6a17bda"},
    {"22fc82db5b606998ad45099b7978b5b4f9dd4ea6017e57370ac56141caaabd12", "880d05c5ee599e5f151e302f",
     "3e3eb5747e390f7bc80e748233484ffc",
     "2e122a478e64463286f8b489dcdd09c8"},
    {"fc00960ddd698d35728c5ac607596b51b3f89741d14c25b8badac91976120d99", "a424a32a237f0df530f05e30",
     "cfb7e05e3157f0c90549d5c786506311",
     "dcdcb9e4004b852a0da12bdf255b4ddd"},
    {"69749943092f5605bf971e185c191c618261b2c7cc1693cda1080ca2fd8d5111", "bd0d62c02ee682069bd1e128",
     "6967dce878f03b643bf5cdba596a7af3",
     "378f796ae543e1b29115cc18acd193f4"},
    {"fc4875db84819834b1cb43828d2f0ae3473aa380111c2737e82a9ab11fea1f19", "da6a684d3ff63a2d109decd6",
     "91b6fa2ab4de44282ffc86c8cde6e7f5",
     "504e81d2e7877e4dad6f31cdeb07bdbd"},
    {"9f9fe7d2a26dcf59d684f1c0945b5ffafe0a4746845ed317d35f3ed76c93044d", "13b59971cd4dd36b19ac7104",
     "190a6934f45f89c90067c2f62e04c53b",
     "4f636a294bfbf51fc0e131d694d5c222"},
    {"ab9155d7d81ba6f33193695cf4566a9b6e97a3e409f57159ae6ca49655cca071", "26a9f8d665d163ddb92d035d",
     "4a203ac26b951a1f673c6605653ec02d",
     "437ea77a3879f010691e288d6269a996"},
    {"0f1c62dd80b4a6d09ee9d787b1b04327aa361529ffa3407560414ac47b7ef7bc", "c87613a3b70d2a048f32cb9a",
     "8f23d404be2d9e888d219f1b40aa29e8",
     "36d8a309acbb8716c9c08c7f5de4911e"},
    {"f3e954a38956df890255f01709e457b33f4bfe7ecb36d0ee50f2500471eebcde", "9799abd3c52110c704b0f36a",
     "ddb70173f44157755b6c9b7058f40cb7",
     "b323ae3abcb415c7f420876c980f4858"},
    {"0625316534fbd82fe8fdea50fa573c462022c42f79e8b21360e5a6dce66dde28", "da64a674907cd6cf248f5fbb",
     "f24d48e04f5a0d987ba7c745b73b0364",
     "df360b810f27e794673a8bb2dc0d68b0"},
    {"28f045ac7c4fe5d4b01a9dcd5f1ad3efff1c4f170fc8ab8758d97292868d5828", "5d85de95b0bdc44514143919",
     "601d2158f17ab3c7b4dcb6950fbdcdde",
     "42c3f527418cf2c3f5d5010ccba8f271"},
    {"19310eed5f5f44eb47075c105eb31e36bbfd1310f741b9baa66a81138d357242", "a1247120138fa4f0e96c992c",
     "29d746414333e0f72b4c3f44ec6bfe42",
     "d5997e2f956df3fa2c2388e20f30c480"},
    {"886cff5f3e6b8d0e1ad0a38fcdb26de97e8acbe79f6bed66959a598fa5047d65", "3a8efa1cd74bbab5448f9945",
     "519fee519d25c7a304d6c6aa1897ee1eb8c59655",
     "f6d47505ec96c98a42dc3ae719877b87"},
    {"6937a57d35fe6dc3fc420b123bccdce874bd4c18f2e7c01ce2faf33d3944fd9d", "a87247797b758467b96310f3",
     "ead961939a33dd578f8e93db8b28a1c85362905f",
     "599de3ecf22cb867f03f7f6d9fd7428a"},
    {"e65a331776c9dcdf5eba6c59e05ec079d97473bcdce84daf836be323456263a0", "ca731f768da01d02eb8e727e",
     "d7274586517bf1d8da866f4a47ad0bcf2948a862",
     "a8abe7a8085f25130a7206d37a8aaf6d"},
    {"77bb1b6ef898683c981b2fc899319ffbb6000edca22566b634db3a3c804059e5", "354a19283769b3b991b05a4c",
     "b5566251a8a8bec212dc08113229ff8590168800",
     "e5c2dccf8fc7f296cac95d7071cb8d7d"},
    {"2a43308d520a59ed51e47a3a915e1dbf20a91f0886506e481ad3de65d50975b4", "bcbf99733d8ec90cb23e6ce6",
     "eb88288729289d26fe0e757a99ad8eec96106053",
     "01b0196933aa49123eab4e1571250383"},
    {"2379b35f85102db4e7aecc52b705bc695d4768d412e2d7bebe999236783972ff", "918998c4801037b1cd102faa",
     "b3722309e0f066225e8d1659084ebb07a93b435d",
     "dfb18aee99d1f67f5748d4b4843cb649"},
    {"98b3cb7537167e6d14a2a8b2310fe94b715c729fdf85216568150b556d0797ba", "bca5e2e5a6b30f18d263c6b2",
     "260d3d72db70d677a4e3e1f3e11431217a2e4713",
     "d6b7560f8ac2f0a90bad42a6a07204bc"},
    {"30341ae0f199b10a15175d00913d5029526ab7f761c0b936a7dd5f1b1583429d", "dbe109a8ce5f7b241e99f7af",
     "fe4bdee5ca9c4806fa024715fbf66ab845285fa7",
     "ae91daed658e26c0d126575147af9899"},
    {"8232b6a1d2e367e9ce1ea8d42fcfc83a4bc8bdec465c6ba326e353ad9255f207", "cd2fb5ff9cf0f39868ad8685",
     "02418b3dde54924a9628de06004c0882ae4ec3bb",
     "d5308f63708675ced19b2710afd2db49"},
    {"f9a132a50a508145ffd8294e68944ea436ce0f9a97e181f5e0d6c5d272311fc1", "892991b54e94b9d57442ccaf",
     "4e0fbd3799da250fa27911b7e68d7623bfe60a53",
     "89881d5f786e6d53e0d19c3b4e6887d8"},
    {"0e3746e5064633ea9311b2b8427c536af92717de20eeb6260db1333c3d8a8114", "f84c3a1c94533f7f25cec0ac",
     "8c0d41e6135338c8d3e63e2a5fa0a9667ec9a580",
     "479ccfe9241de2c474f2edebbb385c09"},
    {"b997e9b0746abaaed6e64b63bdf64882526ad92e24a2f5649df055c9ec0f1daa", "f141d8d71b033755022f0a7d",
     "681d6583f527b1a92f66caae9b1d4d028e2e631e",
     "b30442a6395ec13246c48b21ffc65509"},
    {"87660ec1700d4e9f88a323a49f0b871e6aaf434a2d8448d04d4a22f6561028e0", "2a07b42593cd24f0a6fe406c",
     "1dd239b57185b7e457ced73ebba043057f049edd",
     "df7a501049b37a534098cb45cb9c21b7"},
    {"ea4792e1f1717b77a00de4d109e627549b165c82af35f33ca7e1a6b8ed62f14f", "7453cc8b46fe4b93bcc48381",
     "46d98970a636e7cd7b76fc362ae88298436f834f",
     "518dbacd36be6fba5c12871678a55516"},
    {"34892cdd1d48ca166f7ba73182cb97336c2c754ac160a3e37183d6fb5078cec3", "ed3198c5861b78c71a6a4eec",
     "a6fa6d0dd1e0b95b4609951bbbe714de0ae0ccfa",
     "c6387795096b348ecf1d1f6caaa3c813"},
    {"f4069bb739d07d0cafdcbc609ca01597f985c43db63bbaaa0debbb04d384e49c", "d25ff30fdc3d464fe173e805",
     "3e1449c4837f0892f9d55127c75c4b25d69be334baf5f19394d2d8bb460cbf2120e14736d0f634aa792feca20e455f11",
     "805ec2931c2181e5bfb74fa0a975f0cf"},
    {"62189dcc4beb97462d6c0927d8a270d39a1b07d72d0ad28840badd4f68cf9c8b", "859fda5247c888823a4b8032",
     "b28d1621ee110f4c9d709fad764bba2dd6d291bc003748faac6d901937120d41c1b7ce67633763e99e05c71363fceca8",
     "27330907d0002880bbb4c1a1d23c0be2"},
    {"59012d85a1b90aeb0359e6384c9991e7be219319f5b891c92c384ade2f371816", "3c9cde00c23912cff9689c7c",
     "e5daf473a470860b55210a483c0d1a978d8add843c2c097f73a3cda49ac4a614c8e887d94e6692309d2ed97ebe1eaf5d",
     "048239e4e5c2c8b33890a7c950cda852"},
    {"4be09b408ad68b890f94be5efa7fe9c917362712a3480c57cd3844935f35acb7", "8f350bd3b8eea173fc7370bc",
     "2819d65aec942198ca97d4435efd9dd4d4393b96cf5ba44f09bce4ba135fc8636e8275dcb515414b8befd32f91fc4822",
     "a133cb7a7d0471dbac61fb41589a2efe"},
    {"13cb965a4d9d1a36efad9f6ca1ba76386a5bb160d80b0917277102357ac7afc8", "f313adec42a66d13c3958180",
     "717b48358898e5ccfea4289049adcc1bb0db3b3ebd1767ac24fb2b7d37dc80ea2316c17f14fb51b5e18cd5bb09afe414",
     "81b4ef7a84dc4a0b1fddbefe37f53852"},
    {"d27f1bebbbdef0edca393a6261b0338abbc491262eab0737f55246458f6668cc", "fc062f857886e278f3a567d2",
     "2bae92dea64aa99189de8ea4c046745306002e02cfb46a41444ce8bfcc329bd4205963d9ab5357b026a4a34b1a861771",
     "5c5a6c4613f1e522596330d45f243fdd"},
    {"7b4d19cd3569f74c7b5df61ab78379ee6bfa15105d21b10bf6096699539006d0", "fbed5695c4a739eded97b1e3",
     "c6f2e5d663bfaf668d014550ef2e66bf89978799a785f1f2c79a2cb3eb3f2fd4076207d5f7e1c284b4af5cffc4e46198",
     "7101b434fb90c7f95b9b7a0deeeb5c81"},
    {"d3431488d8f048590bd76ec66e71421ef09f655d7cf8043bf32f75b4b2e7efcc", "cc766e98b40a81519fa46392",
     "93320179fdb40cbc1ccf00b872a3b4a5f6c70b56e43a84fcac5eb454a0a19a747d452042611bf3bbaafd925e806ffe8e",
     "3afcc336ce8b7191eab04ad679163c2a"},
    {"a440948c0378561c3956813c031f81573208c7ffa815114ef2eee1eb642e74c6", "c1f4ffe54b8680832eed8819",
     "253438f132b18e8483074561898c5652b43a82cc941e8b4ae37e792a8ed6ec5ce2bcec9f1ffcf4216e46696307bb774a",
     "129445f0a3c979a112a3afb10a24e245"},
    {"798706b651033d9e9bf2ce064fb12be7df7308cf45df44776588cd391c49ff85", "5a43368a39e7ffb775edfaf4",
     "926b74fe6381ebd35757e42e8e557601f2287bfc133a13fd86d61c01aa84f39713bf99a8dc07b812f0274c9d3280a138",
     "89fe481a3d95c03a0a9d4ee3e3f0ed4a"},
    {"c3aa2a39a9fef4a466618d1288bb62f8da7b1cb760ccc8f1be3e99e076f08eff", "9965ba5e23d9453d7267ca5b",
     "93efb6a2affc304cb25dfd49aa3e3ccdb25ceac3d3cea90dd99e38976978217ad5f2b990d10b91725c7fd2035ecc6a30",
     "00a94c18a4572dcf4f9e2226a03d4c07"},
    {"14e06858008f7e77186a2b3a7928a0c7fcee22136bc36f53553f20fa5c37edcd", "32ebe0dc9ada849b5eda7b48",
     "6c0152abfa485b8cd67c154a5f0411f22121379774d745f40ee577b028fd0e188297581561ae972223d75a24b488aed7",
     "2625b0ba6ee02b58bc529e43e2eb471b"},
    {"fbb56b11c51a093ce169a6990399c4d741f62b3cc61f9e8a609a1b6ae8e7e965", "9c5a953247e91aceceb9defb",
     "46cb5c4f617916a9b1b2e03272cb0590ce716498533047d73c81e4cbe9278a3686116f5632753ea2df52efb3551aea2d",
     "4f3b82e6be4f08756071f2c46c31fedf"},
    {"b303bf02f6a8dbb5bc4baccab0800db5ee06de648e2fae299b95f135c9b107cc", "906495b67ef4ce00b44422fa",
     "872c6c370926535c3fa1baec031e31e7c6c82808c8a060742dbef114961c314f1986b2131a9d91f30f53067ec012c6b7",
     "64dde37169082d181a69107f60c5c6bb"},
    {"29f5f8075903063cb6d7050669b1f74e08a3f79ef566292dfdef1c06a408e1ab", "35f25c48b4b5355e78b9fb3a",
     "107e2e23159fc5c0748ca7a077e5cc053fa5c682ff5269d350ee817f8b5de4d3972041d107b1e2f2e54ca93b72cd0408",
     "fee5a9baebb5be0165deaa867e967a9e"},
    {"03ccb7dbc7b8425465c2c3fc39ed0593929ffd02a45ff583bd89b79c6f646fe9", "fd119985533bd5520b301d12",
     "98e68c10bf4b5ae62d434928fc6405147c6301417303ef3a703dcfd2c0c339a4d0a89bd29fe61fecf1066ab06d7a5c31a48ffbfed22f749b17e9bd0dc1c6f8fbd6fd4587184db964d5456132106d782338c3f117ec05229b0899",
     "cf54e7141349b66f248154427810c87a"},
    {"57e112cd45f2c57ddb819ea651c206763163ef016ceead5c4eae40f2bbe0e4b4", "188022c2125d2b1fcf9e4769",
     "09c8f445ce5b71465695f838c4bb2b00624a1c9185a3d552546d9d2ee4870007aaf3007008f8ae9affb7588b88d09a90e58b457f88f1e3752e3fb949ce378670b67a95f8cf7f5c7ceb650efd735dbc652cae06e546a5dbd861bd",
     "9efcddfa0be21582a05749f4050d29fe"},
    {"a4ddf3cab7453aaefad616fd65d63d13005e9459c17d3173cd6ed7f2a86c921f", "06177b24c58f3be4f3dd4920",
     "f95b046d80485e411c56b834209d3abd5a8a9ddf72b1b916679adfdde893044315a5f4967fd0405ec297aa332f676ff0fa5bd795eb609b2e4f088db1cdf37ccff0735a5e53c4c12173a0026aea42388a7d7153a8830b8a901cf9",
     "9d1bd8ecb3276906138d0b03fcb8c1bb"},
    {"24a92b24e85903cd4aaabfe07c310df5a4f8f459e03a63cbd1b47855b09c0be8", "22e756dc898d4cf122080612",
     "2e01b2536dbe376be144296f5c38fb099e008f962b9f0e896334b6408393bff1020a0e442477abfdb1727213b6ccc577f5e16cb057c8945a07e307264b65979aed96b5995f40250ffbaaa1a1f0eccf394015f6290f5e64dfe5ca",
     "0d7f1aed4708a03b0c80b2a18785c96d"},
    {"15276fc64438578e0ec53366b90a0e23d93910fec10dc3003d9b3f3fa72db702", "c5e931946d5caebc227656d2",
     "3f967c83ba02e77c14e9d41185eb87f172250e93edb0f82b6742c124298ab69418358eddefa39fedc3cade9d80f036d864a59ead37c87727c56c701a8cd9634469ff31c704f5ee39354157e6558467b92824da36b1c071bedfe9",
     "a0ffa19adcf31d061cd0dd46d24015ef"},
    {"ec09804a048bb854c71618b5a3a1c590910fc8a68455139b719486d2280ea59a", "d0b1247e7121a9276ac18ca3",
     "66b1d39d414596308e866b04476e053b71acd1cd07ce80939577ebbeace0430f7e4c0c185fe1d97ac7569950c83db40bbed0f1d173e1aa0dc28b4773705032d97551f7fcef7f55e4b69f88df650032dfc5232c156641104b5397",
     "8440e6d864ab778f9be478f203162d86"},
    {"4adf86bfa547725e4b80365a5a327c107040facfff007dc35102066bd6a995c4", "b1018cc331911255a55a0795",
     "053ca4428c990b4456d3c1895d5d52deff675896de9faa53d8cf241255f4a31dc3399f15d83be380256616e5af043abfb37552655adf4f2e68dda24bc3736951134f359d9c0e288bb798b6c3ea46239231a3cb280066db9862e7",
     "c7424f38084930bfc5edc1fcf1e7608d"},
    {"3c92e0d1e39a3c766573c4646c768c402ccff48a56682a93433512abf0456e00", "d57f319e590191841d2b98bd",
     "840d9394aa240e52ba152151c12acd1cd44881e8549dc832b71a45da7efcc74fb7e844d9fec25e5d497b8fb8f47f328c8d99045a19e366e6ce5e19dc26f67a81a94fa6c97c314d886e7b56eff144c09f6fa519db6308bc73422e",
     "cb4ef72dbda4914d7434f9686f823e2f"},
    {"b66ba39733888a9e0a2e30452844161dc33cb383c02ce16c4efad5452509b5b5", "937cb665e37059b2e40359f2",
     "dbcd9694a8834860034e8ede3a5bd419fcf91c005ad99f488aa623f581622093f9d41e6a68e20fd202f302bcfc4417ca89090bfcd4d5224e8ff4eb5bbae4ecb27baa239f59c2f99cd47c0a269c497906b41a8f320a3dd2dc2de2",
     "bdc8249302d9d666cf7168317c118743"},
    {"2f9fcd1043455695638c991a1b1d35ad57c18ef0727322747b7991abc3d787f3", "d06cf548f62869f4bed7a318",
     "432023c12cf1f614e1005112a17dbe6c5d54022a95cf6335a5bc55004c75f09a5699739ecf928e1c78d03dad5096a17a084afe1cc22041bbdfb5985bd08b0dcc59d2b08cd86b7aad597c4cd7b4ba6d6a7370b83995a6511a1f9e",
     "322eb84fb6884f10cfb766c2e3ec779e"},
    {"21c5839a63e1230c06b086341c96ab74585e69bced94332caeb1fa77d510c24f", "5ab6e5ed6ee733be7250858c",
     "c92f08e30f67d42516133c48e97b65cc9e124365e110aba5e7b2cbe83debcc99edf4eb0007af052bda22d85900271b1897af4fd9ace6a2d09d984ac3de79d05de0b105a81b12542b2c48e27d409fd6992dd062d6055d6fc66842",
     "53b0e450309d146459f2a1e46c9d9e23"},
    {"25a144f0fdba184125d81a87e7ed82fad33c701a094a67a81fe4692dc69afa31", "8bf575c5c2b45b4efc6746e4",
     "2a367cb0d3b7c5b8320b3cf95e82b6ba0bba1d09a2055885dedd9ef5641623682212103238b8f775cce42ddfd4f66382f2c3a5e8d6dff9163ced83580a75705574026b55db90f75f8abb3014c9a707021dedc075da38bebbf0a0",
     "0e2ce9cac8dfcedb0572ec6cab621efd"},
    {"42bc841b3b03a807cd366a35ecec8a6aebef7c4cba0ec8cb8da0da41df8ccef1", "1bd46f85df5f4b3a126ee315",
     "ede3dcddbdc7d8e5d034c01661332ec349cb4e7a9fbaaf7abe2c647587db86cd427ce66908e070bc49ef838747e06b45ac486dfbea6f8698b4625e21e69db8327ec05cfd74accbe67ab644948cdb554af179a1e264e08fe16641",
     "633ab6aaf5b32b53a794f6be6262fc5f"},
    {"c25b8500be73210596fc4a9fb4d84d1a3379a91e3f0a6cc4177d996046627679", "b56c48c0c4cd318b20437002",
     "bcd14dd043fdc8c327957e1c1428698543ec8602521a7c74788d296d37d4828f10f90656883d2531c702ebda2dc0a68dab00154577454455fad986ff8e0973098dbf370ff703ed98222b945726ed9be7909210ddbc672e99fdd9",
     "8171d4ff60fe7ef6de0288326aa73223"},
    {"dd95259bc8eefa3e493cb1a6ba1d8ee2b341d5230d50363094a2cc3433b3d9b9", "a1a6ced084f4f13990750a9e",
     "d46db90e13684b26149cb3b7f776e228a0538fa1892c418aaad07aa08d3076f4a52bee8f130ff560db2b8d1009e9260fa6233fc22733e050c9e4f7cc699062765e261dffff1159e9060b26c8065dfab04055b58c82c340d987c9",
     "9e120b01899fe2cb3e3a0b0c05045940"},
};

std::vector<uint8_t> bytes(const std::string& hex) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i < hex.size(); i += 2) out.push_back(uint8_t(std::stoul(hex.substr(i, 2), nullptr, 16)));
    return out;
}

template <size_t N>
std::array<uint8_t, N> fixed(const std::string& hex) {
    const std::vector<uint8_t> v = bytes(hex);
    std::array<uint8_t, N> a{};
    CHECK(v.size() == N);
    std::copy(v.begin(), v.end(), a.begin());
    return a;
}

// gmac() is CommonCrypto on macOS and the portable path elsewhere, so both are held to every vector.
RT_TEST(both_paths_give_the_nist_tags) {
    for (const Vector& v : kVectors) {
        const rt::ContentKey key(fixed<32>(v.key));
        const auto iv = fixed<12>(v.iv);
        const auto tag = fixed<16>(v.tag);
        const std::vector<uint8_t> aad = bytes(v.aad);
        CHECK(rt::gmac(key, iv, aad.data(), aad.size()) == tag);
        CHECK(rt::gmac_portable(key, iv, aad.data(), aad.size()) == tag);
    }
}

RT_TEST(both_paths_agree_at_every_length_and_past_the_parallel_size) {
    const rt::ContentKey key(fixed<32>(kVectors[0].key));
    std::vector<uint8_t> data((size_t(2) << 20) + 5);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 131 + (i >> 8));
    const auto nonce = rt::content_nonce(rt::ContentKind::kSnapshot, 1, 2, 3);
    for (size_t n = 0; n <= 65; ++n) CHECK(rt::gmac(key, nonce, data.data(), n) == rt::gmac_portable(key, nonce, data.data(), n));
    CHECK(rt::gmac(key, nonce, data.data(), data.size()) == rt::gmac_portable(key, nonce, data.data(), data.size()));
    // The four blocks cover every byte once, whatever the length and whether or not they run in parallel.
    for (const size_t n : {size_t(0), size_t(3), size_t(4), size_t(1027), data.size()}) {
        const rt::ContentTag t = rt::content_tag(key, rt::ContentKind::kPage, 7, 9, data.data(), n);
        const size_t q = n / 4;
        for (uint32_t b = 0; b < 4; ++b)
            CHECK(t[b] == rt::gmac_portable(key, rt::content_nonce(rt::ContentKind::kPage, b, 7, 9), data.data() + q * b,
                                            b == 3 ? n - 3 * q : q));
    }
}

RT_TEST(a_nonce_holds_every_field) {
    using K = rt::ContentKind;
    const std::set<rt::GmacNonce> all = {
        rt::content_nonce(K::kPage, 0, 1, 1),          rt::content_nonce(K::kSnapshot, 0, 1, 1),
        rt::content_nonce(K::kPage, 1, 1, 1),          rt::content_nonce(K::kPage, 0, 0x01000001u, 1),
        rt::content_nonce(K::kPage, 0, 1, rt::kMaxTagWrites), rt::content_nonce(K::kPage, 0, 1, uint64_t(1) << 32),
    };
    CHECK(all.size() == 6);
    const auto n = rt::content_nonce(K::kSnapshot, 3, 0x01020304u, 0x0a0b0c0d0e0fu);
    CHECK((n == rt::GmacNonce{2, 3, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15}));
}

RT_TEST(write_numbers_rise_and_refuse_at_the_end) {
    CHECK(rt::next_tag_write(0, rt::ContentKind::kPage, 0) == 1);
    CHECK(rt::next_tag_write(rt::kMaxTagWrites - 1, rt::ContentKind::kPage, 0) == rt::kMaxTagWrites);
    CHECK_FAILS(rt::next_tag_write(rt::kMaxTagWrites, rt::ContentKind::kSnapshot, 4), RT_INTERNAL);
}

// Two keys from the system do not tag alike.
RT_TEST(each_key_from_the_system_is_its_own) {
    const auto a = rt::ContentKey::from_os(), b = rt::ContentKey::from_os();
    const auto nonce = rt::content_nonce(rt::ContentKind::kPage, 0, 0, 1);
    CHECK(rt::gmac(*a, nonce, "x", 1) == rt::gmac(*a, nonce, "x", 1));
    CHECK(rt::gmac(*a, nonce, "x", 1) != rt::gmac(*b, nonce, "x", 1));
}

}  // namespace

RT_TEST_MAIN()
