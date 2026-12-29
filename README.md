Last updated: 2026-12-07

# مكتبة dinox للغة APL

مكتبة dinox للغة APL. كلمات عربية للغة APL تلف حزمة Python الحقيقية `dinox`.

## التثبيت

```
عمار مكتبة تحميل dinox
```

أو من داخل مشروعك:

```apl
استورد dinox
```

## الاستخدام

المكتبة بتلف حزمة Python اسمها `dinox`، فلازم تكون متسطبة:

```
pip install dinox
```

## الكلمات اللي بتضيفها

**25 عنصراً عربياً** (الدوال: 25، الثوابت: 0).

| الكلمة | تقابل في Python | النوع |
|---|---|---|
| `دينوكس_بيانات_جينيراتينج_جينيرات_ديريفاتيف_ينفورميد_ينكودير_ديكوديرس_فروم_فول_جاكوبيانس` | `dinox.data_generating.generate_derivative_informed_encoder_decoders_from_full_jacobians` | دالة |
| `دينوكس_بيانات_جينيراتينج_جينيرات_كاوبليد_ينكودير_ديكوديرس_فروم_فول_جاكوبيانس` | `dinox.data_generating.generate_coupled_encoder_decoders_from_full_jacobians` | دالة |
| `دينوكس_بيانات_جينيراتينج_جينيرات_لاتينت_بيانات_فور_دينو_ترينينج` | `dinox.data_generating.generate_latent_data_for_dino_training` | دالة |
| `دينوكس_بيانات_جينيراتينج_جينيرات_مومينت_باسيد_ينكودير_ديكوديرس` | `dinox.data_generating.generate_moment_based_encoder_decoders` | دالة |
| `دينوكس_بيانات_لودينج_أضف_سكواريد_نورمس_من_يتش_ينتري` | `dinox.data_loading.add_squared_norms_of_each_entry` | دالة |
| `دينوكس_بيانات_لودينج_تشيك_باتش_حجم_فاليديتي` | `dinox.data_loading.check_batch_size_validity` | دالة |
| `دينوكس_بيانات_لودينج_حمّل_بيتري_اس_قاموس_من_نب_اريس_فروم_ديسك` | `dinox.data_loading.load_pytree_as_dict_of_np_arrays_from_disk` | دالة |
| `دينوكس_بيانات_لودينج_حمّل_بيتري_فروم_ديسك` | `dinox.data_loading.load_pytree_from_disk` | دالة |
| `دينوكس_بيانات_لودينج_حمّل_ينكوديد_بيانات_اند_أضف_نويس` | `dinox.data_loading.load_encoded_data_and_add_noise` | دالة |
| `دينوكس_بيانات_لودينج_حمّل_ينكوديد_ترينينج_فاليداتيون_اند_تيستينج_بيانات` | `dinox.data_loading.load_encoded_training_validation_and_testing_data` | دالة |
| `دينوكس_بيانات_لودينج_ديفيك_بوت_بيتري` | `dinox.data_loading.device_put_pytree` | دالة |
| `دينوكس_بيانات_لودينج_ديفيك_جلب_بيتري` | `dinox.data_loading.device_get_pytree` | دالة |
| `دينوكس_بيانات_لودينج_فرّغ_بيتري_إلى_ديسك` | `dinox.data_loading.dump_pytree_to_disk` | دالة |
| `دينوكس_ترينينج_وتيلس_ترين_اند_تيست_دينو` | `dinox.training_utils.train_and_test_dino` | دالة |
| `دينوكس_ترينينج_وتيلس_حمّل_ينكوديد_بيانات_ترين_اند_تيست_دينو` | `dinox.training_utils.load_encoded_data_train_and_test_dino` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_إعداد_اند_يقكس_مودول` | `dinox.equinox_nn_factories.config_and_eqx_module` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_بارتيون_يقكس_ن_حسب_ترينابيليتي` | `dinox.equinox_nn_factories.partion_eqx_nn_by_trainability` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_بويلد_يكوينوكس_MLP_فروم_إعداد` | `dinox.equinox_nn_factories.build_equinox_MLP_from_config` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_بويلد_يكوينوكس_MLP_فروم_إعداد_اند_حمّل_ويغتس` | `dinox.equinox_nn_factories.build_equinox_MLP_from_config_and_load_weights` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_إعداد` | `dinox.equinox_nn_factories.EquinoxMLPConfig` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_إعداد_إنشاء_عشوائي_ينيتياليزير_مفتاح` | `dinox.equinox_nn_factories.EquinoxMLPConfig.create_random_initializer_key` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_إعداد_سيرياليز_عشوائي_ينيتياليزير_مفتاح` | `dinox.equinox_nn_factories.EquinoxMLPConfig.serialize_random_initializer_key` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_غلاف` | `dinox.equinox_nn_factories.EquinoxMLPWrapper` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_غلاف_إنشاء_موديل` | `dinox.equinox_nn_factories.EquinoxMLPWrapper.create_model` | دالة |
| `دينوكس_يكوينوكس_ن_فاكتوريس_يكوينوكس_MLP_غلاف_سيرياليز_يفيريثينج` | `dinox.equinox_nn_factories.EquinoxMLPWrapper.serialize_everything` | دالة |
