func0:
test rdi, rdi
je L1
cmp dword ptr [rdi + 0xc], 0x0
jg L0
push rbx
mov rax, qword ptr [rdi + 0x70]
mov rbx, rdi
mov rdi, rax
call func1
mov rdi, rbx
pop rbx
L0:
mov qword ptr [rdi + 0x70], 0x0
L1:
ret
