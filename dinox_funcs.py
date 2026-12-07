"""مولّد تلقائياً — مكتبة dinox لـ APL.

مكتبة dinox للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية dinox، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

DINOX_FUNCS = {
    "دينوكس_بيانات_جينيراتينج_جينيرات_ديريفاتيف_ينفورميد_ينكودير_ديكوديرس_فروم_فول_جاكوبيانس": "dinox.data_generating.generate_derivative_informed_encoder_decoders_from_full_jacobians",
    "دينوكس_بيانات_جينيراتينج_جينيرات_كاوبليد_ينكودير_ديكوديرس_فروم_فول_جاكوبيانس": "dinox.data_generating.generate_coupled_encoder_decoders_from_full_jacobians",
    "دينوكس_بيانات_جينيراتينج_جينيرات_لاتينت_بيانات_فور_دينو_ترينينج": "dinox.data_generating.generate_latent_data_for_dino_training",
    "دينوكس_بيانات_جينيراتينج_جينيرات_مومينت_باسيد_ينكودير_ديكوديرس": "dinox.data_generating.generate_moment_based_encoder_decoders",
    "دينوكس_بيانات_لودينج_أضف_سكواريد_نورمس_من_يتش_ينتري": "dinox.data_loading.add_squared_norms_of_each_entry",
    "دينوكس_بيانات_لودينج_تشيك_باتش_حجم_فاليديتي": "dinox.data_loading.check_batch_size_validity",
    "دينوكس_بيانات_لودينج_حمّل_بيتري_اس_قاموس_من_نب_اريس_فروم_ديسك": "dinox.data_loading.load_pytree_as_dict_of_np_arrays_from_disk",
    "دينوكس_بيانات_لودينج_حمّل_بيتري_فروم_ديسك": "dinox.data_loading.load_pytree_from_disk",
    "دينوكس_بيانات_لودينج_حمّل_ينكوديد_بيانات_اند_أضف_نويس": "dinox.data_loading.load_encoded_data_and_add_noise",
    "دينوكس_بيانات_لودينج_حمّل_ينكوديد_ترينينج_فاليداتيون_اند_تيستينج_بيانات": "dinox.data_loading.load_encoded_training_validation_and_testing_data",
    "دينوكس_بيانات_لودينج_ديفيك_بوت_بيتري": "dinox.data_loading.device_put_pytree",
    "دينوكس_بيانات_لودينج_ديفيك_جلب_بيتري": "dinox.data_loading.device_get_pytree",
    "دينوكس_بيانات_لودينج_فرّغ_بيتري_إلى_ديسك": "dinox.data_loading.dump_pytree_to_disk",
    "دينوكس_ترينينج_وتيلس_ترين_اند_تيست_دينو": "dinox.training_utils.train_and_test_dino",
    "دينوكس_ترينينج_وتيلس_حمّل_ينكوديد_بيانات_ترين_اند_تيست_دينو": "dinox.training_utils.load_encoded_data_train_and_test_dino",
    "دينوكس_يكوينوكس_ن_فاكتوريس_إعداد_اند_يقكس_مودول": "dinox.equinox_nn_factories.config_and_eqx_module",
    "دينوكس_يكوينوكس_ن_فاكتوريس_بارتيون_يقكس_ن_حسب_ترينابيليتي": "dinox.equinox_nn_factories.partion_eqx_nn_by_trainability",
    "دينوكس_يكوينوكس_ن_فاكتوريس_بويلد_يكوينوكس_MLP_فروم_إعداد": "dinox.equinox_nn_factories.build_equinox_MLP_from_config",
    "دينوكس_يكوينوكس_ن_فاكتوريس_بويلد_يكوينوكس_MLP_فروم_إعداد_اند_حمّل_ويغتس": "dinox.equinox_nn_factories.build_equinox_MLP_from_config_and_load_weights",
    "دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_إعداد": "dinox.equinox_nn_factories.EquinoxMLPConfig",
    "دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_إعداد_إنشاء_عشوائي_ينيتياليزير_مفتاح": "dinox.equinox_nn_factories.EquinoxMLPConfig.create_random_initializer_key",
    "دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_إعداد_سيرياليز_عشوائي_ينيتياليزير_مفتاح": "dinox.equinox_nn_factories.EquinoxMLPConfig.serialize_random_initializer_key",
    "دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_غلاف": "dinox.equinox_nn_factories.EquinoxMLPWrapper",
    "دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_غلاف_إنشاء_موديل": "dinox.equinox_nn_factories.EquinoxMLPWrapper.create_model",
    "دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_غلاف_سيرياليز_يفيريثينج": "dinox.equinox_nn_factories.EquinoxMLPWrapper.serialize_everything",
}

DINOX_CONSTS = {
}

IMPORT_MODULES = ['dinox', 'dinox.data_generating', 'dinox.data_loading', 'dinox.equinox_nn_factories', 'dinox.training_utils']
IMPORT_CHECK = r"(?<![\w.])(?:dinox)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

DINOX_HELP = [
    "# dinox - مكتبة dinox للغة APL",
]

_DINOX_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _dinox_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in DINOX_CONSTS:
        return DINOX_CONSTS[word]
    if word in DINOX_FUNCS:
        return DINOX_FUNCS[word] + (open_paren or "")
    return match.group(0)


def DINOX_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _DINOX_TOKEN.sub(_dinox_replace, text)
