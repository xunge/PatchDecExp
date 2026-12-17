func0:
push rbp
mov rbp, rsp
sub rsp, 0x10
mov qword ptr [rbp - 0x8], rdi
cmp qword ptr [rbp - 0x8], 0x0
je L1
mov rax, qword ptr [rbp - 0x8]
cmp dword ptr [rax + 0xc], 0x0
jne L0
mov rax, qword ptr [rbp - 0x8]
mov rdi, qword ptr [rax + 0x70]
call func1
L0:
mov rax, qword ptr [rbp - 0x8]
mov qword ptr [rax + 0x70], 0x0
L1:
add rsp, 0x10
pop rbp
ret
