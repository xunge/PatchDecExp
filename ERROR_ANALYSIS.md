# 错误分析

dev_cases 有 43 条生成不完整，115 个正例未给出有效编辑，47 个对照误报。额外 2305 行，漏掉 2875 行。至少一侧 O0 和两侧高优化的 token F1 分别为 44.56%、34.87%。

legacy24 有 0 条生成不完整，55 个正例未给出有效编辑，27 个对照误报。额外 1130 行，漏掉 858 行。至少一侧 O0 和两侧高优化的 token F1 分别为 40.70%、49.70%。

matrix 有 188 条生成不完整，1014 个正例未给出有效编辑，0 个对照误报。额外 4558 行，漏掉 9009 行。至少一侧 O0 和两侧高优化的 token F1 分别为 26.27%、34.79%。

original_test 有 52 条生成不完整，139 个正例未给出有效编辑，0 个对照误报。额外 2449 行，漏掉 3366 行。至少一侧 O0 和两侧高优化的 token F1 分别为 57.25%、36.34%。

screen 有 6 条生成不完整，10 个正例未给出有效编辑，6 个对照误报。额外 145 行，漏掉 180 行。至少一侧 O0 和两侧高优化的 token F1 分别为 49.71%、38.75%。

test_cases 有 33 条生成不完整，103 个正例未给出有效编辑，49 个对照误报。额外 1793 行，漏掉 2195 行。至少一侧 O0 和两侧高优化的 token F1 分别为 52.41%、37.48%。

样例来自 matched_domainCompact 的 test_cases。每类取首个，缺失类别不虚构样本。原始记录在各实验目录的 .pred.jsonl 文件。

### 编辑精确匹配

913a3cd8d7df5a55cc2733cceb3ad32cd83dc940fd306718f00b0b9db81d6aae · O0O0

参考编辑

```diff
-  func2(arg1, arg0);
+  func2(arg1, NULL, 0, arg0);
```

预测编辑（展示最多 900 字符）

```diff
-  func2(arg1, arg0);
+  func2(arg1, NULL, 0, arg0);
```

### 无变化正确

706cd0c749fdb6cadebcd27b49ff03bd6a3320410fff9aaa32f4ef834409f051 · O3O0

参考编辑

```diff
未检测到带前缀的修改行
```

预测编辑（展示最多 900 字符）

```diff
未检测到带前缀的修改行
```

### 误报

c26960e6499bc04f3e188b283272d879130cad5d1104dade6bbf1b57af65d055 · O1O3

参考编辑

```diff
未检测到带前缀的修改行
```

预测编辑（展示最多 900 字符）

```diff
-  type1 var0 = (arg0->field_0x58 == 0) ? (arg0->field_0x50 ? 1 : 0) : 2;
+  type1 var0 = (arg0->field_0x58 == 0) ? (arg0->field_0x50 ? 1 : 0) : 2;
```

### 漏报

ee5b706bcb71a65d1a99eae8008c978b3c595fcd1a2d6a76bf387fd7c7ae1e2f · O2O1

参考编辑

```diff
-      ((void)(0));
+      const int var14 = (var0 + var10 >= var5) ? var5 - 1 : var0 + var10;
-      for (var9 = var1 + 1; var9 <= var0 + var10; ++var9) {
+      for (var9 = var1 + 1; var9 <= var14; ++var9) {
```

预测编辑（展示最多 900 字符）

```diff
未检测到带前缀的修改行
```

### 部分或错误修改

b374d01c697e49da5d46ae03d9009b783d0330632cdae1d5cfc627866931bf08 · O0O0

参考编辑

```diff
-    global0(arg0, arg1, arg2);
+    func2(arg0, arg1, arg2);
-    arg2->field_0xcac = (arg0->field_0xcac == arg1->field_0xcac) ? arg0->field_0xcac : (0xffffffff);
```

预测编辑（展示最多 900 字符）

```diff
-    global0(arg0, arg1, arg2);
-    arg2->field_0xcac = (arg0->field_0xcac == arg1->field_0xcac ? arg0->field_0xcac : -1);
+    func2(arg0, arg1, arg2);
```

### 格式或长度失败

847e9dde1659d1ebfb09bd010ce02cd90867dae37904efcdcc70f66f3c8a92dd · O2O2

参考编辑

```diff
-        const int var7 = func6(arg0, arg1, var6, var2, arg2, var3, arg5, arg4, var4, arg8, arg9);
+        const int var7 =
+            func6(arg0, arg1, var6, var2, arg2, var3, arg5, arg4, var4, arg8, arg9, arg6);
```

预测编辑（展示最多 900 字符）

```diff
未检测到带前缀的修改行
```
